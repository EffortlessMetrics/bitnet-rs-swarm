//! Explicit, local inference for the five-case M3 Air corpus.
//! The separate scorecard command only reads receipts.

use super::{
    APPLE_M3_AIR_CPU_NEON, M3_RESIDENT_SCORECARD_BASELINE, M3_RESIDENT_SCORECARD_BASELINE_SHA256,
    command_output_trimmed, sha256_hex, write_m3_resident_scorecard,
};
use crate::commands::{
    AnswerCorpusCommand,
    answer_corpus::{M3_PREFILL_SCHEMA, ResidentPrefill},
};
use crate::model_cache;
use anyhow::{Context, Result, ensure};
use bitnet_common::apple_m3_air;
use clap::Args;
use std::fs;
use std::path::{Path, PathBuf};

const CORPUS: &str = "ci/quality/bitnet-answer-corpus.yaml";
const CORPUS_SHA256: &str = "fbaa68282e41c3160a3b7a7e80c78248800b3832f6fd52e611bebfc86204915e";
const TOKENIZER: &str = concat!(
    "bitnet-rs/tokenizers/microsoft-bitnet-2b/",
    "04c3b9ad9361b824064a1f25ea60a8be9599b127/tokenizer.json"
);

#[derive(Args, Debug)]
pub(super) struct Run {
    /// Accepted Microsoft 2B ggml-model-i2_s.gguf. Defaults to the local model cache.
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Strict external tokenizer.json. Defaults to the pinned local tokenizer cache.
    #[arg(long, value_name = "PATH")]
    tokenizer: Option<PathBuf>,

    /// New directory for answer.json, individual runs, scorecard.json and scorecard.md.
    /// Defaults to a fresh directory under target/m3-resident.
    #[arg(long, value_name = "DIR")]
    output_dir: Option<PathBuf>,

    /// Batch the prompt prefix or run the original one-token-at-a-time control.
    #[arg(long, value_enum, default_value = "batched")]
    prefill: ResidentPrefill,

    /// Emit only the validated JSON scorecard on stdout.
    #[arg(long)]
    json: bool,
}

impl Run {
    pub(super) fn execute(self, device: Option<&str>) -> Result<()> {
        ensure!(
            device.is_none_or(|d| d == APPLE_M3_AIR_CPU_NEON),
            "mac m3-resident-run requires --device {APPLE_M3_AIR_CPU_NEON}"
        );
        ensure!(
            env!("BITNET_CLI_PROFILE_FAMILY") == "release",
            "mac m3-resident-run requires a release build. Build with cargo build --release --locked -p bitnet-cli --no-default-features --features cpu,full-cli"
        );
        let chip = command_output_trimmed("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]);
        let machine = command_output_trimmed("/usr/sbin/sysctl", &["-n", "hw.model"]);
        ensure!(
            cfg!(all(target_os = "macos", target_arch = "aarch64", feature = "cpu"))
                && apple_m3_air::matches_host_identity(
                    chip.as_deref().unwrap_or_default(),
                    None,
                    machine.as_deref()
                ),
            "mac m3-resident-run requires a native Apple M3 MacBook Air CPU build. Use mac m3-resident-scorecard to inspect an existing receipt"
        );

        // Reject a different checkout or corpus before opening a 1.2 GB model.
        let baseline =
            checked_input(M3_RESIDENT_SCORECARD_BASELINE, M3_RESIDENT_SCORECARD_BASELINE_SHA256)?;
        let corpus = checked_input(CORPUS, CORPUS_SHA256)?;
        let model = match self.model {
            Some(path) => path,
            None => model_cache::resolve_cache_root(None)?
                .join("microsoft-bitnet-2b-i2s/ggml-model-i2_s.gguf"),
        };
        let tokenizer = match self.tokenizer {
            Some(path) => path,
            None => dirs::cache_dir()
                .context("cannot resolve tokenizer cache, pass --tokenizer")?
                .join(TOKENIZER),
        };
        for (flag, path) in [("--model", &model), ("--tokenizer", &tokenizer)] {
            ensure!(
                path.is_file(),
                "missing local file {}. Pass {flag} PATH. No files were downloaded",
                path.display()
            );
        }

        let output = self.output_dir.unwrap_or_else(|| {
            Path::new("target/m3-resident")
                .join(chrono::Utc::now().format("%Y%m%dT%H%M%S%.9fZ").to_string())
        });
        create_run_dir(&output)?;
        let answer = output.join("answer.json");
        let command = AnswerCorpusCommand {
            corpus: CORPUS.into(),
            model,
            model_id: None,
            tokenizer: Some(tokenizer),
            device: Some(APPLE_M3_AIR_CPU_NEON.into()),
            json_out: answer.clone(),
            dry_run: false,
            per_prompt_timeout_seconds: None,
            fail_on_quality: true,
            dump_logit_steps: None,
            logits_topk: 10,
            cpu_kernel: None,
            resident_session: true,
            case_ids: Vec::new(),
        };
        eprintln!("Running five M3 Air CPU/NEON cases in {}", output.display());
        command.write_receipt(APPLE_M3_AIR_CPU_NEON, Some((self.prefill, &corpus)))?;
        let (scorecard, markdown) = write_m3_resident_scorecard(
            &answer,
            &baseline,
            &output.join("scorecard.json"),
            &output.join("scorecard.md"),
        )?;
        if self.json {
            println!("{}", serde_json::to_string_pretty(&scorecard)?);
        } else {
            println!("{markdown}");
            println!("Reports saved in {}", output.display());
        }
        Ok(())
    }
}

// Git may expand LF to CRLF on checkout. Only the two pinned repository
// text files use the Git blob digest. Hash local receipts and models verbatim.
pub(super) fn reference_sha256(bytes: &[u8]) -> Result<String> {
    if !bytes.contains(&b'\r') {
        return Ok(sha256_hex(bytes));
    }
    Ok(sha256_hex(std::str::from_utf8(bytes)?.replace("\r\n", "\n").as_bytes()))
}

fn checked_input(path: &str, sha: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path)
        .with_context(|| format!("cannot read {path}. Run from the repository root"))?;
    ensure!(reference_sha256(&bytes)? == sha, "{path} differs from the committed M3 Air reference");
    Ok(bytes)
}

fn create_run_dir(dir: &Path) -> Result<()> {
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    // Claim the leaf atomically. A failed run can never pick up an old scorecard.
    fs::create_dir(dir).with_context(|| {
        format!("cannot create {}. Use a new --output-dir for each run", dir.display())
    })
}

// Check the source counts against the measured prompt IDs before reducing
// them to an offline scorecard. Older resident receipts recorded no mode.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct Prefill {
    mode: ResidentPrefill,
    tokens: usize,
    forward_calls: usize,
}

impl Prefill {
    fn label(&self) -> &'static str {
        match self.mode {
            ResidentPrefill::Sequential => "sequential",
            ResidentPrefill::Batched => "batched",
        }
    }

    pub(super) fn command(&self) -> String {
        format!(
            "cargo run --release --locked -p bitnet-cli --no-default-features --features cpu,full-cli -- mac m3-resident-run --prefill {}",
            self.label()
        )
    }
}

fn requires_prefill(receipt: &serde_json::Value) -> Result<bool> {
    match receipt["schema_version"].as_str() {
        Some("1.0.0") => Ok(false),
        Some(M3_PREFILL_SCHEMA) => Ok(true),
        _ => anyhow::bail!("unsupported M3 resident schema_version"),
    }
}

pub(super) fn observed_prefill(
    resident: &serde_json::Value,
    cases: &[serde_json::Value],
) -> Result<Option<Prefill>> {
    let session = &resident["resident_session"];
    if !requires_prefill(resident)? {
        ensure!(
            session.get("prefill_mode").is_none()
                && cases.iter().all(|case| case["resident_session"].get("prefill_mode").is_none()
                    && case["timing"].get("prefill_forward_calls").is_none()),
            "legacy M3 receipts cannot contain prefill mode or forward calls"
        );
        return Ok(None);
    }
    let mode = session.get("prefill_mode").context("missing M3 prefill mode")?;
    let mut summary = Prefill {
        mode: serde_json::from_value(mode.clone()).context("invalid M3 prefill mode")?,
        tokens: 0,
        forward_calls: 0,
    };
    for case in cases {
        let tokens = case["token_ids"]["prompt"]
            .as_array()
            .and_then(|ids| ids.len().checked_sub(1))
            .context("missing M3 prompt IDs")?;
        let calls = case["timing"]["prefill_forward_calls"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .context("missing or invalid M3 prefill call count")?;
        ensure!(
            case["resident_session"]["prefill_mode"] == *mode
                && case["timing"]["prefill_tokens"] == tokens
                && case["prompt_prefill"]["tokens"] == tokens
                && case["prompt_prefill"]["exercised"] == (tokens > 0)
                && calls == tokens.div_ceil(summary.mode.batch_size()),
            "inconsistent M3 prefill for {}",
            case["id"]
        );
        summary.tokens += tokens;
        summary.forward_calls += calls;
    }
    Ok(Some(summary))
}

pub(super) fn validate_prefill(receipt: &serde_json::Value) -> Result<Option<Prefill>> {
    let command = receipt["setup_build_friction"]["measured_run_command"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .context("missing M3 measured_run_command")?;
    if !requires_prefill(receipt)? {
        ensure!(
            receipt.get("prefill").is_none() && !command.contains("m3-resident-run"),
            "legacy M3 scorecard cannot contain a prefill result or run command"
        );
        return Ok(None);
    }
    let raw = receipt.get("prefill").context("missing M3 prefill metadata")?;
    let summary: Prefill =
        serde_json::from_value(raw.clone()).context("invalid M3 prefill metadata")?;
    let tokens = super::M3_SCORECARD_CASES.iter().map(|case| case.3).sum::<usize>();
    let calls = super::M3_SCORECARD_CASES
        .iter()
        .map(|case| case.3.div_ceil(summary.mode.batch_size()))
        .sum::<usize>();
    ensure!(
        summary.tokens == tokens && summary.forward_calls == calls && command == summary.command(),
        "M3 scorecard prefill counts or command disagree with the recorded mode"
    );
    Ok(Some(summary))
}

pub(super) fn prefill_description(receipt: &serde_json::Value) -> Result<String> {
    Ok(match validate_prefill(receipt)? {
        Some(p) => format!(
            "The {} prefill processed {} tokens in {} forward calls.",
            p.label(),
            p.tokens,
            p.forward_calls
        ),
        None => "The receipt does not record a prefill mode or call count.".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mac::tests::{test_m3_resident_scorecard_pair, test_m3_scorecard};
    use clap::Parser;
    use serde_json::{Value, json};

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        run: Run,
    }

    #[test]
    fn apple_m3_local_run_defaults_and_inputs() -> Result<()> {
        let run = Cli::try_parse_from(["m3-resident-run"])?.run;
        assert_eq!(run.prefill, ResidentPrefill::Batched);
        assert!(run.model.is_none() && run.tokenizer.is_none() && run.output_dir.is_none());
        assert!(!run.json);
        assert!(run.execute(Some("apple-m4-cpu-neon")).is_err());
        let run = Cli::try_parse_from([
            "m3-resident-run",
            "--prefill",
            "sequential",
            "--model",
            "some model",
            "--tokenizer",
            "tokenizer.json",
            "--output-dir",
            "fresh run",
            "--json",
        ])?
        .run;
        assert_eq!(run.prefill, ResidentPrefill::Sequential);
        assert_eq!(run.model.as_deref(), Some(Path::new("some model")));
        assert_eq!(run.output_dir.as_deref(), Some(Path::new("fresh run")));
        assert!(run.json);
        assert!(Cli::try_parse_from(["m3-resident-run", "--prefill", "auto"]).is_err());
        let corpus_path =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../", "ci/quality/bitnet-answer-corpus.yaml");
        checked_input(corpus_path, CORPUS_SHA256)?;
        assert!(checked_input(corpus_path, "invalid").is_err());
        Ok(())
    }

    #[test]
    fn apple_m3_local_run_accepts_git_line_endings_only() -> Result<()> {
        let root = tempfile::tempdir()?;
        let file = root.path().join("checkout");
        let name = file.to_str().context("non-UTF8 test path")?;
        for (path, sha) in [
            (CORPUS, CORPUS_SHA256),
            (M3_RESIDENT_SCORECARD_BASELINE, M3_RESIDENT_SCORECARD_BASELINE_SHA256),
        ] {
            let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(path);
            let lf = fs::read_to_string(reference)?.replace("\r\n", "\n");
            let crlf = lf.replace('\n', "\r\n");
            for text in [&lf, &crlf] {
                fs::write(&file, text)?;
                assert_eq!(checked_input(name, sha)?, text.as_bytes());
            }
            for changed in [format!("{crlf} "), lf.replace('\n', "\r")] {
                fs::write(&file, changed)?;
                assert!(checked_input(name, sha).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn apple_m3_local_run_never_overwrites_previous_evidence() -> Result<()> {
        let root = tempfile::tempdir()?;
        let dir = root.path().join("runs/example");
        create_run_dir(&dir)?;
        let old = dir.join("scorecard.json");
        fs::write(&old, b"earlier run")?;
        assert!(create_run_dir(&dir).is_err());
        assert_eq!(fs::read(old)?, b"earlier run");
        Ok(())
    }

    fn measured(mode: &str) -> Result<Value> {
        let (mut resident, _) = test_m3_resident_scorecard_pair()?;
        resident["schema_version"] = M3_PREFILL_SCHEMA.into();
        resident["resident_session"]["prefill_mode"] = mode.into();
        for case in resident["cases"].as_array_mut().context("no cases")? {
            let n = case["token_ids"]["prompt"].as_array().context("missing prompt")?.len() - 1;
            case["resident_session"]["prefill_mode"] = mode.into();
            case["timing"]["prefill_tokens"] = n.into();
            case["timing"]["prefill_forward_calls"] = if mode == "batched" { 1 } else { n }.into();
            case["prompt_prefill"]["tokens"] = n.into();
            case["prompt_prefill"]["exercised"] = true.into();
        }
        Ok(resident)
    }

    #[test]
    fn apple_m3_local_run_reports_verified_work_and_reproduction_mode() -> Result<()> {
        for (mode, calls) in [("sequential", 69), ("batched", 5)] {
            let resident = measured(mode)?;
            let scorecard = test_m3_scorecard(&resident)?;
            assert_eq!(scorecard["schema_version"], M3_PREFILL_SCHEMA);
            assert_eq!(scorecard["work_item"], "M3MBA-039");
            crate::mac::validate_mac_receipt_value(Path::new("scorecard.json"), &scorecard)?;
            let summary = validate_prefill(&scorecard)?.context("missing prefill")?;
            assert_eq!(summary.label(), mode);
            assert_eq!(summary.tokens, 69);
            assert_eq!(summary.forward_calls, calls);
            let command = summary.command();
            let (_, args) = command.split_once(" -- mac ").context("missing mac command")?;
            let rerun = Cli::try_parse_from(args.split_whitespace())?.run;
            assert_eq!(rerun.prefill, summary.mode);
            let markdown =
                crate::mac::render_m3_resident_scorecard(Path::new("scorecard.json"), &scorecard)?;
            assert!(
                markdown.contains(&format!(
                    "{mode} prefill processed 69 tokens in {calls} forward calls"
                ))
            );
        }
        let (old, _) = test_m3_resident_scorecard_pair()?;
        assert!(validate_prefill(&test_m3_scorecard(&old)?)?.is_none());
        Ok(())
    }

    #[test]
    fn apple_m3_local_run_cannot_lose_all_prefill_evidence() -> Result<()> {
        let path = Path::new("input.json");
        let (mut stripped, _) = test_m3_resident_scorecard_pair()?;
        // A versioned receipt with none of the new fields must never be
        // interpreted as an old run, even with the legacy reproduction command.
        let mut scorecard = test_m3_scorecard(&stripped)?;
        stripped["schema_version"] = M3_PREFILL_SCHEMA.into();
        scorecard["schema_version"] = M3_PREFILL_SCHEMA.into();
        scorecard["work_item"] = "M3MBA-039".into();
        assert!(crate::mac::validate_mac_receipt_value(path, &stripped).is_err());
        assert!(test_m3_scorecard(&stripped).is_err());
        assert!(crate::mac::validate_mac_receipt_value(path, &scorecard).is_err());
        let mut current = measured("batched")?;
        current["resident_session"]
            .as_object_mut()
            .context("session")?
            .remove("cargo_profile_family");
        for case in current["cases"].as_array_mut().context("cases")? {
            case["resident_session"]
                .as_object_mut()
                .context("case")?
                .remove("cargo_profile_family");
        }
        assert!(test_m3_scorecard(&current).is_err());
        Ok(())
    }

    #[test]
    fn apple_m3_local_run_rejects_inconsistent_prefill() -> Result<()> {
        let resident = measured("batched")?;
        let path = Path::new("input.json");
        for (key, wrong) in [
            ("/schema_version", json!("1.0.0")),
            ("/schema_version", json!("2.0.0")),
            ("/resident_session", json!(null)),
            ("/resident_session/prefill_mode", json!("unknown")),
            ("/cases/0/resident_session/prefill_mode", json!("sequential")),
            ("/cases/0/timing/prefill_tokens", json!(19)),
            ("/cases/1/prompt_prefill/tokens", json!(null)),
            ("/cases/3/timing/prefill_forward_calls", json!(2)),
        ] {
            let mut edited = resident.clone();
            *edited.pointer_mut(key).context("missing case field")? = wrong;
            assert!(crate::mac::validate_mac_receipt_value(path, &edited).is_err(), "{key}");
            assert!(test_m3_scorecard(&edited).is_err(), "{key}");
        }
        let scorecard = test_m3_scorecard(&resident)?;
        for (key, wrong) in [
            ("/schema_version", json!("1.0.0")),
            ("/schema_version", json!(null)),
            ("/work_item", json!("M3MBA-038")),
            (
                "/setup_build_friction/build_profile_for_measured_run",
                json!(super::super::M3_UNRECORDED_PROFILE),
            ),
            ("/prefill/mode", json!("sequential")),
            ("/prefill/tokens", json!(70)),
            ("/prefill/forward_calls", json!(69)),
            ("/setup_build_friction/measured_run_command", json!("other")),
        ] {
            let mut edited = scorecard.clone();
            *edited.pointer_mut(key).context("missing scorecard field")? = wrong;
            assert!(crate::mac::validate_mac_receipt_value(path, &edited).is_err(), "{key}");
        }
        Ok(())
    }
}

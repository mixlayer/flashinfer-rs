//! Build script for selecting pinned FlashInfer runtime wheel metadata.
//!
//! High-level flow:
//! 1. Read pinned wheel metadata from `Cargo.toml`, keyed by CUDA variant
//!    (`cu130`) and architecture (`x86_64`/`aarch64`).
//! 2. Detect build-host CUDA toolkit version (accepts CUDA 13.0 through 13.4) and
//!    detect Cargo target architecture.
//! 3. Select FlashInfer providers and Apache TVM-FFI entries
//!    from the shared cu130 family.
//! 4. Generate `OUT_DIR/embedded_wheels.rs` with pinned filename/url/sha256
//!    constants consumed by runtime initialization.
//!
//! Build-time does not download wheel bytes. Runtime performs synchronous
//! download into cache on first use.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fmt::Write;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

#[path = "src/provider.rs"]
mod provider;

const MANIFEST_FILE: &str = "Cargo.toml";
const EMBEDDED_WHEELS_RS: &str = "embedded_wheels.rs";

fn main() {
    if let Err(error) = run() {
        panic!("build script failed: {error}");
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed={MANIFEST_FILE}");
    println!("cargo:rerun-if-changed=src/provider.rs");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let manifest_path = manifest_dir.join(MANIFEST_FILE);

    let pinned = parse_pinned_wheels(&manifest_path)?;
    let target_arch = current_target_arch()?;
    let cuda_tag = detect_build_host_cuda_tag()?;
    let flashinfer_providers = select_wheel_metadata(
        "flashinfer_jit_cache",
        &pinned.flashinfer_jit_cache,
        cuda_tag,
        &target_arch,
    )?;
    let flashinfer_providers = select_providers(
        flashinfer_providers,
        env::var("CUDA_COMPUTE_CAP").ok().as_deref(),
    )?;
    let tvmffi_wheel = select_wheel_metadata(
        "apache_tvm_ffi",
        &pinned.apache_tvm_ffi,
        cuda_tag,
        &target_arch,
    )?;

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let module_path = out_dir.join(EMBEDDED_WHEELS_RS);
    write_embedded_wheels_module(&module_path, &flashinfer_providers, tvmffi_wheel)?;

    Ok(())
}

#[derive(Debug, Deserialize)]
struct ManifestToml {
    package: ManifestPackage,
}

#[derive(Debug, Deserialize)]
struct ManifestPackage {
    metadata: Option<ManifestMetadata>,
}

#[derive(Debug, Deserialize)]
struct ManifestMetadata {
    flashinfer_rs: Option<FlashInferRsMetadata>,
}

#[derive(Debug, Deserialize)]
struct FlashInferRsMetadata {
    pinned_wheels: Option<PinnedWheelsMetadata>,
}

#[derive(Debug, Deserialize)]
struct PinnedWheelsMetadata {
    flashinfer_jit_cache: CudaWheelMetadata<BTreeMap<String, WheelMetadata>>,
    apache_tvm_ffi: CudaWheelMetadata<WheelMetadata>,
}

#[derive(Debug, Deserialize)]
struct CudaWheelMetadata<T> {
    cu130: ArchWheelMetadata<T>,
}

#[derive(Debug, Deserialize)]
struct ArchWheelMetadata<T> {
    x86_64: T,
    aarch64: T,
}

#[derive(Debug, Clone, Deserialize)]
struct WheelMetadata {
    filename: String,
    url: String,
    sha256: String,
}

#[derive(Clone, Copy, Debug)]
enum CudaTag {
    Cu130,
}

impl CudaTag {
    fn metadata_key(self) -> &'static str {
        match self {
            Self::Cu130 => "cu130",
        }
    }
}

fn parse_pinned_wheels(
    manifest_path: &Path,
) -> Result<PinnedWheelsMetadata, Box<dyn std::error::Error>> {
    let manifest = fs::read_to_string(manifest_path)?;
    let parsed: ManifestToml = toml::from_str(&manifest)?;
    let pinned = parsed
        .package
        .metadata
        .and_then(|m| m.flashinfer_rs)
        .and_then(|m| m.pinned_wheels)
        .ok_or("missing [package.metadata.flashinfer_rs.pinned_wheels] configuration")?;

    let providers = &pinned.flashinfer_jit_cache.cu130;
    for (arch, wheels) in [
        ("x86_64", &providers.x86_64),
        ("aarch64", &providers.aarch64),
    ] {
        if wheels.is_empty() {
            return Err(format!("no FlashInfer cu130 provider wheels for {arch}").into());
        }
        for (provider, wheel) in wheels {
            validate_wheel_metadata(
                &format!("flashinfer_jit_cache.cu130.{arch}.{provider}"),
                wheel,
            )?;
        }
    }
    validate_cuda_wheel_metadata("apache_tvm_ffi", &pinned.apache_tvm_ffi)?;

    Ok(pinned)
}

fn validate_cuda_wheel_metadata(
    name: &'static str,
    wheels: &CudaWheelMetadata<WheelMetadata>,
) -> Result<(), Box<dyn std::error::Error>> {
    validate_wheel_metadata(&format!("{name}.cu130.x86_64"), &wheels.cu130.x86_64)?;
    validate_wheel_metadata(&format!("{name}.cu130.aarch64"), &wheels.cu130.aarch64)?;
    Ok(())
}

fn validate_wheel_metadata(
    name: &str,
    wheel: &WheelMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    if wheel.filename.trim().is_empty() {
        return Err(format!("metadata for `{name}` has empty filename").into());
    }
    if wheel.url.trim().is_empty() {
        return Err(format!("metadata for `{name}` has empty url").into());
    }
    if wheel.sha256.len() != 64 || !wheel.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "metadata for `{name}` has invalid sha256 `{}` (expected 64 hex chars)",
            wheel.sha256
        )
        .into());
    }
    Ok(())
}

fn current_target_arch() -> Result<String, Box<dyn std::error::Error>> {
    let arch = env::var("CARGO_CFG_TARGET_ARCH")
        .unwrap_or_else(|_| env::consts::ARCH.to_string())
        .trim()
        .to_string();
    if arch.is_empty() {
        return Err("unable to resolve target architecture".into());
    }
    Ok(arch)
}

fn select_wheel_metadata<'a, T>(
    wheel_name: &'static str,
    wheels: &'a CudaWheelMetadata<T>,
    cuda_tag: CudaTag,
    target_arch: &str,
) -> Result<&'a T, Box<dyn std::error::Error>> {
    let by_arch = match cuda_tag {
        CudaTag::Cu130 => &wheels.cu130,
    };

    match target_arch {
        "x86_64" => Ok(&by_arch.x86_64),
        "aarch64" => Ok(&by_arch.aarch64),
        _ => Err(format!(
            "unsupported target architecture `{target_arch}` for `{wheel_name}` {cuda}; supported: x86_64, aarch64",
            cuda = cuda_tag.metadata_key(),
        )
        .into()),
    }
}

// A portable build supports every provider for its CPU architecture. A targeted
// image uses the same restricted metadata for prefetch and runtime initialization.
fn select_providers(
    providers: &BTreeMap<String, WheelMetadata>,
    capability: Option<&str>,
) -> Result<BTreeMap<String, WheelMetadata>, Box<dyn std::error::Error>> {
    let Some(value) = capability.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(providers.clone());
    };
    let sm = value.parse::<u32>().map_err(|_| {
        format!(
            "CUDA_COMPUTE_CAP must be a numeric compute capability such as 90 or 121, got {value:?}"
        )
    })?;
    let (tag, wheel) =
        provider::provider_for_compute_capability((sm / 10) as i32, (sm % 10) as i32)
            .and_then(|tag| providers.get_key_value(tag))
            .ok_or_else(|| {
                format!(
                    "no FlashInfer provider for CUDA_COMPUTE_CAP={value} on this CPU architecture"
                )
            })?;
    Ok(BTreeMap::from([(tag.clone(), wheel.clone())]))
}

fn detect_build_host_cuda_tag() -> Result<CudaTag, Box<dyn std::error::Error>> {
    if let Some((version, source)) = detect_cuda_version_from_version_json()? {
        if let Some(tag) = cuda_tag_from_version(&version) {
            return Ok(tag);
        }
        return Err(format!(
            "unsupported CUDA version `{version}` detected via `{source}`; supported build-host versions: 13.0 through 13.4"
        )
        .into());
    }

    if let Some(version) = detect_cuda_version_from_nvcc()? {
        if let Some(tag) = cuda_tag_from_version(&version) {
            return Ok(tag);
        }
        return Err(format!(
            "unsupported CUDA version `{version}` detected from `nvcc --version`; supported build-host versions: 13.0 through 13.4"
        )
        .into());
    }

    Err("unable to detect CUDA build-host version; expected CUDA version.json under CUDA_HOME/CUDA_PATH/CUDA_ROOT or /usr/local/cuda, or a working `nvcc --version`".into())
}

fn detect_cuda_version_from_version_json()
-> Result<Option<(String, String)>, Box<dyn std::error::Error>> {
    for path in cuda_version_json_candidates() {
        if !path.is_file() {
            continue;
        }

        let content = fs::read_to_string(&path).map_err(|e| {
            format!(
                "failed reading CUDA version metadata from `{}`: {e}",
                path.display()
            )
        })?;
        if let Some(version) = extract_cuda_version_from_version_json(&content) {
            return Ok(Some((version, path.display().to_string())));
        }
    }
    Ok(None)
}

fn detect_cuda_version_from_nvcc() -> Result<Option<String>, Box<dyn std::error::Error>> {
    let output = match Command::new("nvcc").arg("--version").output() {
        Ok(output) => output,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            println!("cargo:warning=failed to run `nvcc --version`: {err}");
            return Ok(None);
        }
    };

    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        text.push('\n');
        text.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    Ok(extract_cuda_version_from_nvcc_output(&text))
}

fn cuda_version_json_candidates() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for key in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Some(value) = env::var_os(key) {
            let value = PathBuf::from(value);
            if !value.as_os_str().is_empty() {
                roots.push(value);
            }
        }
    }
    roots.push(PathBuf::from("/usr/local/cuda"));

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for root in roots {
        let candidate = root.join("version.json");
        if seen.insert(candidate.clone()) {
            out.push(candidate);
        }
    }
    out
}

fn extract_cuda_version_from_version_json(content: &str) -> Option<String> {
    if let Some(cuda_pos) = content.find("\"cuda\"") {
        let in_cuda_object = &content[cuda_pos..];
        if let Some(version) = extract_json_string_value(in_cuda_object, "version") {
            return Some(version);
        }
    }
    extract_json_string_value(content, "version")
}

fn extract_json_string_value(content: &str, key: &str) -> Option<String> {
    let key_marker = format!("\"{key}\"");
    let key_idx = content.find(&key_marker)?;
    let after_key = &content[key_idx + key_marker.len()..];
    let colon_idx = after_key.find(':')?;
    let value = after_key[colon_idx + 1..].trim_start();
    if !value.starts_with('"') {
        return None;
    }
    let value = &value[1..];
    let end_quote = value.find('"')?;
    Some(value[..end_quote].to_string())
}

fn extract_cuda_version_from_nvcc_output(output: &str) -> Option<String> {
    if let Some(version) = extract_version_after_marker(output, "release ") {
        return Some(version);
    }
    extract_version_after_marker(output, "V")
}

fn extract_version_after_marker(text: &str, marker: &str) -> Option<String> {
    for (index, _) in text.match_indices(marker) {
        let tail = &text[index + marker.len()..];
        let version: String = tail
            .chars()
            .take_while(|ch| ch.is_ascii_digit() || *ch == '.')
            .collect();
        if version.is_empty() {
            continue;
        }
        if version.chars().any(|ch| ch == '.') {
            return Some(version);
        }
    }
    None
}

fn cuda_tag_from_version(version: &str) -> Option<CudaTag> {
    let mut components = version.split('.');
    let major = components.next()?.parse::<u32>().ok()?;
    let minor = components.next()?.parse::<u32>().ok()?;

    match (major, minor) {
        // Keep toolkit acceptance separate from the pinned wheel's build version.
        (13, 0..=4) => Some(CudaTag::Cu130),
        _ => None,
    }
}

fn write_embedded_wheels_module(
    output_path: &Path,
    providers: &BTreeMap<String, WheelMetadata>,
    tvmffi: &WheelMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut source = String::from(
        "// @generated by build.rs.\nconst PINNED_FLASHINFER_PROVIDERS: &[(&str, PinnedWheelMetadata<'static>)] = &[\n",
    );
    for (provider, wheel) in providers {
        writeln!(
            source,
            "    ({provider:?}, {}),",
            wheel_literal("flashinfer_jit_cache", wheel)
        )?;
    }
    source.push_str("];\n");
    writeln!(
        source,
        "const PINNED_APACHE_TVM_FFI: PinnedWheelMetadata<'static> = {};",
        wheel_literal("apache_tvm_ffi", tvmffi)
    )?;

    fs::write(output_path, source)?;
    Ok(())
}

fn wheel_literal(name: &str, wheel: &WheelMetadata) -> String {
    format!(
        "PinnedWheelMetadata {{ logical_name: {name:?}, filename: {:?}, url: {:?}, sha256_hex: {:?} }}",
        wheel.filename, wheel.url, wheel.sha256,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_13_0_through_13_4_select_pinned_cu130_wheels() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(MANIFEST_FILE);
        let pinned = parse_pinned_wheels(&manifest_path).expect("parse pinned wheels");

        for version in ["13.0", "13.0.3", "13.1.1", "13.2.0", "13.3.0", "13.4.99"] {
            let tag = cuda_tag_from_version(version).expect("accepted CUDA version");
            assert_eq!(tag.metadata_key(), "cu130", "CUDA {version}");
            for arch in ["x86_64", "aarch64"] {
                let providers = select_wheel_metadata(
                    "flashinfer_jit_cache",
                    &pinned.flashinfer_jit_cache,
                    tag,
                    arch,
                )
                .expect("select FlashInfer wheel");
                let expected: &[&str] = if arch == "aarch64" {
                    &[
                        "sm100a", "sm103a", "sm110a", "sm120f", "sm121a", "sm80", "sm89", "sm90a",
                    ]
                } else {
                    &["sm100a", "sm103a", "sm120f", "sm80", "sm89", "sm90a"]
                };
                assert_eq!(
                    providers.keys().map(String::as_str).collect::<Vec<_>>(),
                    expected
                );
                for (provider, wheel) in providers {
                    assert_eq!(
                        wheel.filename,
                        format!(
                            "flashinfer_jit_cache_{provider}-0.7.8+cu130-cp39-abi3-manylinux_2_28_{arch}.whl"
                        )
                    );
                }
                let tvmffi =
                    select_wheel_metadata("apache_tvm_ffi", &pinned.apache_tvm_ffi, tag, arch)
                        .expect("select TVM-FFI wheel");
                assert!(tvmffi.filename.starts_with("apache_tvm_ffi-0.1.16-"));
            }
        }
    }

    #[test]
    fn targeted_builds_pin_only_the_matching_provider() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join(MANIFEST_FILE);
        let providers = parse_pinned_wheels(&manifest)
            .unwrap()
            .flashinfer_jit_cache
            .cu130;
        let arm = &providers.aarch64;
        for (cap, tag) in [
            ("86", "sm80"),
            ("90", "sm90a"),
            ("100", "sm100a"),
            ("103", "sm103a"),
            ("120", "sm120f"),
            ("121", "sm121a"),
        ] {
            let selected = select_providers(arm, Some(cap)).unwrap();
            assert_eq!(selected.len(), 1);
            assert_eq!(selected[tag].sha256, arm[tag].sha256);
        }
        assert_eq!(select_providers(arm, None).unwrap().len(), arm.len());
        assert!(select_providers(&providers.x86_64, Some("121")).is_err());
        assert!(select_providers(arm, Some("107")).is_err());
        assert!(select_providers(arm, Some("abc")).is_err());
    }

    #[test]
    fn cuda_wheel_selection_rejects_unsupported_and_malformed_versions() {
        for version in [
            "12.9.1",
            "13.5.0",
            "14.0.0",
            "",
            "13",
            "13.invalid",
            "invalid",
        ] {
            assert!(cuda_tag_from_version(version).is_none(), "CUDA {version}");
        }
    }
}

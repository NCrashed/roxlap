//! Files shared by the unit tests.

/// A minimal two-model `.vox` (3x3x3 each) built in memory — the
/// same synthesis approach as `roxlap-formats`' `book_assets`
/// example.
pub fn test_vox(models: usize) -> Vec<u8> {
    let mut v = Vec::new();
    let chunk = |v: &mut Vec<u8>, id: &[u8; 4], content: &[u8]| {
        v.extend_from_slice(id);
        v.extend_from_slice(&u32::try_from(content.len()).expect("small").to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(content);
    };
    v.extend_from_slice(b"VOX ");
    v.extend_from_slice(&150u32.to_le_bytes());
    let size = [3u32, 3, 3].map(u32::to_le_bytes).concat();
    let mut xyzi = 1u32.to_le_bytes().to_vec();
    xyzi.extend_from_slice(&[1, 1, 1, 7]);
    let per_model = 12 + size.len() + 12 + xyzi.len();
    v.extend_from_slice(b"MAIN");
    v.extend_from_slice(&0u32.to_le_bytes());
    v.extend_from_slice(
        &u32::try_from(per_model * models)
            .expect("small")
            .to_le_bytes(),
    );
    for _ in 0..models {
        chunk(&mut v, b"SIZE", &size);
        chunk(&mut v, b"XYZI", &xyzi);
    }
    v
}

/// Unique per-test scratch dir under the system temp root (kept
/// tiny; the OS reaps it).
pub fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir()
        .join(format!("roxlap-cli-tests-{}", std::process::id()))
        .join(name);
    std::fs::create_dir_all(&d).expect("create scratch dir");
    d
}

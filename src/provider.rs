/// Shared mapping for build-time wheel selection and runtime device dispatch.
pub(crate) fn provider_for_compute_capability(major: i32, minor: i32) -> Option<&'static str> {
    match (major, minor) {
        // SM80 cubins also run on later Ampere GPUs with the same major capability.
        (8, 0..=8) => Some("sm80"),
        (8, 9) => Some("sm89"),
        (9, 0) => Some("sm90a"),
        (10, 0) => Some("sm100a"),
        (10, 3) => Some("sm103a"),
        (11, 0) => Some("sm110a"),
        (12, 0) => Some("sm120f"),
        (12, 1) => Some("sm121a"),
        _ => None,
    }
}

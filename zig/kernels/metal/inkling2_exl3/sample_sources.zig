//! Inkling 2 Mini on-GPU exact histogram sampling and path accept shaders.
pub const sample = @embedFile("sample_mass.metal") ++ "\n" ++ @embedFile("sample_search.metal");

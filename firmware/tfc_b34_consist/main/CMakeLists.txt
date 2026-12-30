idf_component_register(
  SRCS "main.cpp"
  INCLUDE_DIRS "."
  EMBED_FILES "model.tflite" "in40_codes.bin" "c40_out_codes.bin" "x40_raw.bin"
)

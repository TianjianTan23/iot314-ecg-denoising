idf_component_register(
  SRCS "main.cpp"
  INCLUDE_DIRS "."
  EMBED_FILES "model_w8a8.tflite" "x40_raw.bin"
)

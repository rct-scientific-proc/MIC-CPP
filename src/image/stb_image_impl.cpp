// stb_image's implementation, compiled once and without mic's warning flags.
// Only the decoders mic uses: PNG, BMP, and JPEG for the four-ink files
// libjpeg-turbo's simple interface does not convert.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include <stb_image.h>

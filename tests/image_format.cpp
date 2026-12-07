// tests/image_format.cpp — the container sniff that lets a failed decode name the format.
//
// Cases:                      what the file holds:
//   png / jpeg / gif / bmp      the signature each container starts with (stb reads all four)
//   tga_header_fields           TGA has no signature; the header fields alone must identify it
//   tga_rejects_bad_fields      the same fields pushed out of range are not TGA
//   webp_riff                   RIFF....WEBP (a browser's default save, not readable by stb)
//   heic_and_avif_brands        ftyp brands HEIC/AVIF; other ISO media stay unknown
//   short_and_empty             fewer bytes than a signature is unknown, never a guess
//   unknown_garbage             bytes that match nothing are reported as unknown
//
// Run: ./test-image-format   (prints PASS/FAIL per case, exits 1 if any failed)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vision/image_format.hpp"

using tqllm::ImageFormat;
using tqllm::image_format_name;
using tqllm::sniff_image_format;

namespace {

int failures = 0;

void check(bool ok, const char * name, const char * detail) {
    if (ok) {
        std::printf("PASS %s\n", name);
        return;
    }
    std::printf("FAIL %s: %s\n", name, detail);
    failures = 1;
}

ImageFormat sniff(std::vector<uint8_t> bytes) {
    return sniff_image_format(bytes.data(), bytes.size());
}

void expect(std::vector<uint8_t> bytes, ImageFormat want, const char * name) {
    const ImageFormat got = sniff(std::move(bytes));
    if (got == want) {
        std::printf("PASS %s\n", name);
        return;
    }
    std::printf("FAIL %s: got %s, want %s\n", name, image_format_name(got), image_format_name(want));
    failures = 1;
}

// A TGA header with the fields a real 24-bit uncompressed file carries.
std::vector<uint8_t> tga_header(uint8_t colormap_type, uint8_t image_type, uint8_t depth,
                                int width, int height) {
    std::vector<uint8_t> b(18, 0);
    b[1] = colormap_type;
    b[2] = image_type;
    b[12] = uint8_t(width & 0xff);
    b[13] = uint8_t((width >> 8) & 0xff);
    b[14] = uint8_t(height & 0xff);
    b[15] = uint8_t((height >> 8) & 0xff);
    b[16] = depth;
    return b;
}

void png() {
    expect({0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0}, ImageFormat::png, "png");
}

void jpeg() {
    expect({0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 'J', 'F', 'I', 'F'}, ImageFormat::jpeg, "jpeg");
}

void gif() {
    expect({'G', 'I', 'F', '8', '9', 'a', 0, 0}, ImageFormat::gif, "gif");
}

void bmp() {
    expect({'B', 'M', 0x36, 0x00, 0x00, 0x00, 0, 0}, ImageFormat::bmp, "bmp");
}

void tga() {
    // A real uncompressed TGA is 18 bytes of header plus its pixels.
    std::vector<uint8_t> full = tga_header(0, 2, 24, 4, 4);
    full.resize(full.size() + 4 * 4 * 3, 0x40);
    expect(full, ImageFormat::tga, "tga_header_fields");
    expect(tga_header(1, 10, 32, 1, 1), ImageFormat::tga, "tga_rle_colormapped");
}

// Bytes that satisfy the header fields by accident must not be called TGA: a false name is
// worse than none, because it sends the reader after the wrong format.
void tga_rejects_header_only() {
    expect(tga_header(0, 2, 24, 640, 480), ImageFormat::unknown, "tga_rejects_missing_pixels");
    std::vector<uint8_t> junk(64);
    for (size_t i = 0; i < junk.size(); ++i) junk[i] = uint8_t(i);
    expect(junk, ImageFormat::unknown, "tga_rejects_junk_that_mimics_a_header");
}

void tga_rejects_bad_fields() {
    expect(tga_header(0, 2, 24, 0, 480), ImageFormat::unknown, "tga_rejects_zero_width");
    expect(tga_header(0, 7, 24, 640, 480), ImageFormat::unknown, "tga_rejects_unknown_image_type");
    expect(tga_header(0, 2, 7, 640, 480), ImageFormat::unknown, "tga_rejects_odd_depth");
    expect(tga_header(2, 2, 24, 640, 480), ImageFormat::unknown, "tga_rejects_bad_colormap_type");
}

void webp() {
    std::vector<uint8_t> b = {'R', 'I', 'F', 'F', 0x1a, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};
    expect(b, ImageFormat::webp, "webp_riff");
    // A RIFF file that is not WebP (e.g. WAV) must not be called WebP.
    std::vector<uint8_t> wav = {'R', 'I', 'F', 'F', 0x1a, 0, 0, 0, 'W', 'A', 'V', 'E'};
    expect(wav, ImageFormat::unknown, "riff_but_not_webp");
}

void heic_and_avif_brands() {
    auto iso = [](const char * brand) {
        std::vector<uint8_t> b = {0, 0, 0, 0x18, 'f', 't', 'y', 'p',
                                  uint8_t(brand[0]), uint8_t(brand[1]), uint8_t(brand[2]), uint8_t(brand[3])};
        return b;
    };
    expect(iso("heic"), ImageFormat::heic, "heic_brand");
    expect(iso("avif"), ImageFormat::avif, "avif_brand");
    expect(iso("mp42"), ImageFormat::unknown, "other_iso_brand_unknown");
}

void short_and_empty() {
    expect({}, ImageFormat::unknown, "empty_input");
    expect({0x89, 'P'}, ImageFormat::unknown, "two_bytes");
    expect({0xff}, ImageFormat::unknown, "one_byte");
}

void unknown_garbage() {
    std::vector<uint8_t> junk(64);
    for (size_t i = 0; i < junk.size(); ++i) junk[i] = uint8_t(0xA5 ^ i);
    expect(junk, ImageFormat::unknown, "unknown_garbage");
}

void names() {
    check(std::strcmp(image_format_name(ImageFormat::webp), "WebP") == 0, "name_webp",
          "expected WebP");
    check(std::strcmp(image_format_name(ImageFormat::unknown), "an unrecognised format") == 0,
          "name_unknown", "expected a readable phrase, not an empty string");
}

}  // namespace

int main() {
    png();
    jpeg();
    gif();
    bmp();
    tga();
    tga_rejects_bad_fields();
    tga_rejects_header_only();
    webp();
    heic_and_avif_brands();
    short_and_empty();
    unknown_garbage();
    names();
    if (failures) {
        std::printf("some cases failed\n");
        return 1;
    }
    std::printf("all cases passed\n");
    return 0;
}

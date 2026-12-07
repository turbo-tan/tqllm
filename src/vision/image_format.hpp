#pragma once
// What container a picture arrives in, so a failed decode can say which one.
//
// stb_image reads PNG, JPEG, GIF, BMP and TGA (HDR, PSD, PIC and PNM are compiled out in
// vision.cpp). Every other container - WebP and HEIC/AVIF above all, which is what a browser
// saves and what a phone produces - fails at decode, and until now the only thing the caller
// could say was "cannot decode image", with nothing about what the bytes actually were.
//
// Header only, no CUDA: the sniff is unit-tested without a GPU (tests/image_format.cpp).

#include <cstddef>
#include <cstdint>

namespace tqllm {

enum class ImageFormat {
    png, jpeg, gif, bmp, tga,   // stb_image reads these
    webp, heic, avif,           // common, and not read by stb_image
    unknown,
};

inline bool starts_with(const uint8_t * data, size_t bytes, const char * magic, size_t n) {
    if (bytes < n) return false;
    for (size_t i = 0; i < n; ++i)
        if (data[i] != static_cast<uint8_t>(magic[i])) return false;
    return true;
}

// TGA carries no signature: its 18-byte header is the only evidence, so the fields are
// checked for the combinations a real file uses.
inline bool looks_like_tga(const uint8_t * data, size_t bytes) {
    if (bytes < 18) return false;
    const uint8_t id_length = data[0], colormap_type = data[1], image_type = data[2], depth = data[16];
    if (colormap_type > 1) return false;
    if (image_type != 1 && image_type != 2 && image_type != 3 &&
        image_type != 9 && image_type != 10 && image_type != 11) return false;
    if (depth != 8 && depth != 15 && depth != 16 && depth != 24 && depth != 32) return false;
    const int width = data[12] | (data[13] << 8), height = data[14] | (data[15] << 8);
    if (width <= 0 || height <= 0) return false;
    const size_t header = size_t(18) + id_length + (colormap_type ? size_t(data[5] | (data[6] << 8)) *
                                                     size_t(data[7] + 7) / 8 : 0);
    if (bytes < header) return false;
    // The header decides the payload: an uncompressed image must be at least as large as its
    // pixels demand, which is what keeps arbitrary bytes from passing as TGA. RLE types only
    // have to outlast the header.
    if (image_type == 2) {   // uncompressed true colour
        const size_t pixel = (size_t(depth) + 7) / 8;
        if (bytes < header + size_t(width) * size_t(height) * pixel) return false;
    } else if (image_type == 1 || image_type == 3) {   // uncompressed colour-mapped / grey
        const size_t pixel = (size_t(depth) + 7) / 8;
        if (bytes < header + size_t(width) * size_t(height) * pixel) return false;
    }
    return true;
}

// ISO base media files (HEIC, AVIF) put a brand at bytes 8..12 after the `ftyp` box at 4.
inline ImageFormat iso_brand(const uint8_t * data, size_t bytes) {
    if (bytes < 12 || !starts_with(data + 4, bytes - 4, "ftyp", 4)) return ImageFormat::unknown;
    const uint8_t * brand = data + 8;
    if (starts_with(brand, 4, "heic", 4) || starts_with(brand, 4, "heix", 4) ||
        starts_with(brand, 4, "hevc", 4) || starts_with(brand, 4, "heim", 4) ||
        starts_with(brand, 4, "mif1", 4) || starts_with(brand, 4, "msf1", 4))
        return ImageFormat::heic;
    if (starts_with(brand, 4, "avif", 4) || starts_with(brand, 4, "avis", 4))
        return ImageFormat::avif;
    return ImageFormat::unknown;
}

inline ImageFormat sniff_image_format(const void * data, size_t bytes) {
    const auto * p = static_cast<const uint8_t *>(data);
    if (p == nullptr || bytes < 4) return ImageFormat::unknown;
    if (starts_with(p, bytes, "\x89PNG\r\n\x1a\n", 8)) return ImageFormat::png;
    if (starts_with(p, bytes, "\xff\xd8\xff", 3)) return ImageFormat::jpeg;
    if (starts_with(p, bytes, "GIF8", 4)) return ImageFormat::gif;
    if (starts_with(p, bytes, "BM", 2)) return ImageFormat::bmp;
    // RIFF container: the form type at byte 8 says which one.
    if (starts_with(p, bytes, "RIFF", 4) && bytes >= 12 && starts_with(p + 8, bytes - 8, "WEBP", 4))
        return ImageFormat::webp;
    const ImageFormat iso = iso_brand(p, bytes);
    if (iso != ImageFormat::unknown) return iso;
    if (looks_like_tga(p, bytes)) return ImageFormat::tga;
    return ImageFormat::unknown;
}

inline const char * image_format_name(ImageFormat format) {
    switch (format) {
        case ImageFormat::png: return "PNG";
        case ImageFormat::jpeg: return "JPEG";
        case ImageFormat::gif: return "GIF";
        case ImageFormat::bmp: return "BMP";
        case ImageFormat::tga: return "TGA";
        case ImageFormat::webp: return "WebP";
        case ImageFormat::heic: return "HEIC";
        case ImageFormat::avif: return "AVIF";
        case ImageFormat::unknown: break;
    }
    return "an unrecognised format";
}

}  // namespace tqllm

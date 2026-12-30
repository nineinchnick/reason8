/* Reason8 SHA-256 (FIPS 180-4) of a file, for the events to say which model
 * file an AI read: the same hash `reason8 bot build` records in
 * reason8_build.json. Without the engine. GPL-2.0-or-later. */

#ifndef REASON8_SHA256_H
#define REASON8_SHA256_H

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace reason8 {

class Sha256 {
public:
	void Add(const unsigned char* data, std::size_t size)
	{
		length += size;
		for (std::size_t index = 0; index < size; ++index) {
			block[used++] = data[index];
			if (used == 64) {
				Compress();
				used = 0;
			}
		}
	}

	void Add(std::string_view text) { Add(reinterpret_cast<const unsigned char*>(text.data()), text.size()); }

	/* The hash, as 64 lowercase hex digits. Call once. */
	std::string Hex()
	{
		const std::uint64_t bits = length * 8;
		const unsigned char one = 0x80;
		Add(&one, 1);
		const unsigned char zero = 0;
		while (used != 56) {
			Add(&zero, 1);
		}
		for (int shift = 56; shift >= 0; shift -= 8) {
			const unsigned char byte = static_cast<unsigned char>(bits >> shift);
			Add(&byte, 1);
		}
		std::string hex;
		char digits[9];
		for (std::uint32_t word : state) {
			std::snprintf(digits, sizeof(digits), "%08x", static_cast<unsigned>(word));
			hex += digits;
		}
		return hex;
	}

private:
	static std::uint32_t Rotate(std::uint32_t value, int bits) { return (value >> bits) | (value << (32 - bits)); }

	void Compress()
	{
		static constexpr std::uint32_t K[64] = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
			0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7,
			0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
			0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
			0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
			0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c,
			0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
			0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
		std::uint32_t words[64];
		for (int index = 0; index < 16; ++index) {
			words[index] = (std::uint32_t(block[4 * index]) << 24) | (std::uint32_t(block[4 * index + 1]) << 16)
				| (std::uint32_t(block[4 * index + 2]) << 8) | std::uint32_t(block[4 * index + 3]);
		}
		for (int index = 16; index < 64; ++index) {
			const std::uint32_t s0 = Rotate(words[index - 15], 7) ^ Rotate(words[index - 15], 18) ^ (words[index - 15] >> 3);
			const std::uint32_t s1 = Rotate(words[index - 2], 17) ^ Rotate(words[index - 2], 19) ^ (words[index - 2] >> 10);
			words[index] = words[index - 16] + s0 + words[index - 7] + s1;
		}
		std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
		std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
		for (int index = 0; index < 64; ++index) {
			const std::uint32_t s1 = Rotate(e, 6) ^ Rotate(e, 11) ^ Rotate(e, 25);
			const std::uint32_t choose = (e & f) ^ (~e & g);
			const std::uint32_t first = h + s1 + choose + K[index] + words[index];
			const std::uint32_t s0 = Rotate(a, 2) ^ Rotate(a, 13) ^ Rotate(a, 22);
			const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
			const std::uint32_t second = s0 + majority;
			h = g;
			g = f;
			f = e;
			e = d + first;
			d = c;
			c = b;
			b = a;
			a = first + second;
		}
		state[0] += a;
		state[1] += b;
		state[2] += c;
		state[3] += d;
		state[4] += e;
		state[5] += f;
		state[6] += g;
		state[7] += h;
	}

	std::array<std::uint32_t, 8> state = {
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
	unsigned char block[64] = {};
	std::size_t used = 0;
	std::uint64_t length = 0;
};

/* A file's SHA-256 and size; an empty hash when it cannot be read. */
struct FileHash {
	std::string sha256;
	long long bytes = -1;
};

inline FileHash HashFile(const std::string& path)
{
	std::filesystem::path filePath;
	try {
		// the engine's paths are UTF-8; on Windows a narrow path is read in the code page
		filePath = std::filesystem::path(std::u8string(path.begin(), path.end()));
	} catch (...) {
		return {};
	}
	std::error_code statusError;
	if (!std::filesystem::is_regular_file(filePath, statusError) || statusError) {
		return {};
	}
	std::ifstream file;
	try {
		file.open(filePath, std::ios::binary);
	} catch (...) {
		return {};
	}
	if (!file.is_open()) {
		return {};
	}
	Sha256 hash;
	std::vector<char> buffer(1 << 16);
	long long bytes = 0;
	while (file) {
		file.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
		const std::streamsize got = file.gcount();
		if (got > 0) {
			hash.Add(reinterpret_cast<const unsigned char*>(buffer.data()), static_cast<std::size_t>(got));
			bytes += got;
		}
	}
	if (file.bad() || !file.eof()) {
		return {};
	}
	return {hash.Hex(), bytes};
}

/* HashFile, once per path in the process: the AIs that share a model file
 * hash it once. Failed reads are not cached so a later retry can succeed. */
inline FileHash HashOf(const std::string& path)
{
	static std::mutex mutex;
	static std::map<std::string, FileHash> hashes;
	std::lock_guard<std::mutex> lock(mutex);
	const auto found = hashes.find(path);
	if (found != hashes.end()) {
		return found->second;
	}
	const FileHash result = HashFile(path);
	if (!result.sha256.empty() && result.bytes >= 0) {
		hashes.emplace(path, result);
	}
	return result;
}

}  // namespace reason8

#endif  // REASON8_SHA256_H

/* Reason8 networks: the file format and the building blocks the library's
 * networks share (the builders' policy of Policy.h, the army model of
 * ArmyModel.h). GPL-2.0-or-later.
 *
 * A network's file is
 *
 *   1. 8 magic bytes, which name the kind of network;
 *   2. the length of the header in bytes, a little-endian 32-bit number;
 *   3. the header, JSON, with every tensor's name, shape and offset;
 *   4. the numbers of every tensor, little-endian 32-bit floats, row-major.
 *
 * NetworkFile reads it with BARb's jsoncpp, checks that every tensor lies in
 * the file, and evaluates what the networks are made of in plain C++, in
 * 32-bit floats: linear layers, two-layer networks per entity, layer norms,
 * pooling, keys for pointers. ShapeCheck lets a network check, at load, that
 * every tensor its evaluation reads has the shape it reads it with, so that a
 * malformed file fails the load rather than read outside its numbers at
 * decision time. Nothing here needs the engine. */

#ifndef REASON8_NETWORK_H
#define REASON8_NETWORK_H

#include "json/json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

namespace network {

/* Map units an offset is divided by (reason8.policy.network.DISTANCE_SCALE,
 * reason8.army.network.DISTANCE_SCALE). */
constexpr float DISTANCE_SCALE = 1000.f;
/* What a masked logit is set to (reason8.policy.network.NEGATIVE). */
constexpr float NEGATIVE = -1e9f;

/* A float as NumPy's float16 keeps it: rounded to the nearest half, ties to
 * even; overflow to infinity. */
inline float ToHalf(float value)
{
	if (std::isnan(value) || std::isinf(value)) {
		return value;
	}
	const float magnitude = std::fabs(value);
	if (magnitude >= 65520.f) {
		return std::copysign(std::numeric_limits<float>::infinity(), value);
	}
	int exponent = 0;
	std::frexp(magnitude, &exponent);  // magnitude = m * 2^exponent, m in [0.5, 1)
	// a half has 11 significant bits; below 2^-14 its step is fixed at 2^-24
	const int step = std::max(exponent - 11, -24);
	const float unit = std::ldexp(1.f, step);
	return std::copysign(std::nearbyint(magnitude / unit) * unit, value);
}

/* sign(x) * log(1 + |x|), as reason8.policy.samples.signed_log in 32 bits. */
inline float SignedLog(float value)
{
	if (value == 0.f) {
		return 0.f;
	}
	return std::copysign(std::log1p(std::fabs(value)), value);
}

/* A place relative to a centre as a sample keeps it: rounded and cut to 16 bits. */
inline std::int16_t Offset(double value)
{
	const double rounded = std::nearbyint(value);
	return static_cast<std::int16_t>(std::clamp<double>(rounded, -32000, 32000));
}

/* The state formats whose entities a model can be trained on: 7 places a unit
 * that moves where the last 5 s snapshot saw it and does not know a finished
 * structure's health; 8 places it each second and knows that health
 * (LiveEntities.h). A model file says which in its settings ("state_format");
 * one that does not is of format 7. */
constexpr int SNAPSHOT_STATE_FORMAT = 7;
constexpr int EACH_SECOND_STATE_FORMAT = 8;

}  // namespace network

class NetworkFile {
public:
	struct Tensor {
		std::vector<int> shape;
		const float* data = nullptr;
		int Rows() const { return shape.empty() ? 1 : shape[0]; }
		int Columns() const { return shape.size() < 2 ? 1 : shape[1]; }
	};

	std::size_t Bytes() const { return bytes; }
	std::size_t Weights() const { return weightCount; }
	/* The state format of the entities the model was trained on. */
	int StateFormat() const { return stateFormat; }
	/* Whether those entities have units placed each second and structures' health. */
	bool EachSecond() const { return stateFormat >= network::EACH_SECOND_STATE_FORMAT; }

	/* The bytes of the file at `path`; false with `error` set when it cannot be read. */
	static bool ReadBytes(const std::string& path, std::vector<char>& bytes, std::string& error)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file) {
			error = "cannot open " + path;
			return false;
		}
		bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
		return true;
	}

protected:
	NetworkFile() = default;

	/* Reads the header and the numbers of a file of `kind` (for messages) that
	 * starts with the 8 bytes `magic` and whose header's format is one of
	 * `formats`, the current one first; the header into `header`. False with
	 * `error` set when it is not one, or when a tensor does not lie within its
	 * numbers. */
	bool ReadFile(const std::vector<char>& data, const char* magic, const std::vector<std::string>& formats,
		const std::string& kind, Json::Value& header, std::string& error)
	{
		const std::string& format = formats.front();
		const std::size_t magicSize = 8;
		if (data.size() < magicSize + 4 || std::memcmp(data.data(), magic, magicSize) != 0) {
			error = "not " + kind + " file (" + format + ")";
			return false;
		}
		std::uint32_t length = 0;
		for (int byte = 3; byte >= 0; --byte) {
			length = (length << 8) | static_cast<unsigned char>(data[magicSize + byte]);
		}
		const std::size_t start = magicSize + 4;
		if (data.size() < start + length) {
			error = "the " + kind + " file is cut short";
			return false;
		}
		Json::CharReaderBuilder builder;
		std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
		std::string errors;
		if (!reader->parse(data.data() + start, data.data() + start + length, &header, &errors)) {
			error = "cannot read the " + kind + " file's header: " + errors;
			return false;
		}
		try {
			if (std::find(formats.begin(), formats.end(), header["format"].asString()) == formats.end()) {
				error = "a " + kind + " file of format " + header["format"].asString() + ", not " + format;
				return false;
			}
			stateFormat = header["settings"].get("state_format", network::SNAPSHOT_STATE_FORMAT).asInt();
			if (stateFormat != network::SNAPSHOT_STATE_FORMAT && stateFormat != network::EACH_SECOND_STATE_FORMAT) {
				error = "the " + kind + " file's entities are of state format " + std::to_string(stateFormat)
					+ ", which the library cannot give";
				return false;
			}
			const std::size_t count = static_cast<std::size_t>(header["floats"].asUInt64());
			if (data.size() != start + length + 4 * count) {
				error = "the " + kind + " file has " + std::to_string(data.size() - start - length) + " bytes of numbers, not "
					+ std::to_string(4 * count);
				return false;
			}
			floats.resize(count);
			for (std::size_t index = 0; index < count; ++index) {
				const unsigned char* at = reinterpret_cast<const unsigned char*>(data.data() + start + length + 4 * index);
				const std::uint32_t bits = static_cast<std::uint32_t>(at[0]) | (static_cast<std::uint32_t>(at[1]) << 8)
					| (static_cast<std::uint32_t>(at[2]) << 16) | (static_cast<std::uint32_t>(at[3]) << 24);
				std::memcpy(&floats[index], &bits, 4);
			}
			for (const Json::Value& tensor : header["tensors"]) {
				Tensor found;
				std::size_t size = 1;
				for (const Json::Value& dimension : tensor["shape"]) {
					const std::int64_t extent = dimension.asInt64();
					// no dimension of 0, none past what the file holds, and no product past it
					if (extent < 1 || static_cast<std::uint64_t>(extent) > floats.size()
						|| size > floats.size() / static_cast<std::size_t>(extent) || found.shape.size() == 2) {
						error = "tensor " + tensor["name"].asString() + " has a shape the file cannot hold";
						return false;
					}
					found.shape.push_back(static_cast<int>(extent));
					size *= static_cast<std::size_t>(extent);
				}
				const std::size_t offset = static_cast<std::size_t>(tensor["offset"].asUInt64());
				if (found.shape.empty() || offset > floats.size() || size > floats.size() - offset) {
					error = "tensor " + tensor["name"].asString() + " is outside the file";
					return false;
				}
				found.data = floats.data() + offset;
				tensors[tensor["name"].asString()] = found;
			}
		} catch (const std::exception& exception) {
			error = "malformed " + kind + " file: " + exception.what();
			return false;
		}
		bytes = data.size();
		weightCount = floats.size();
		return true;
	}

	void SetFileMetadata(std::size_t fileBytes, std::size_t weights, int format)
	{
		bytes = fileBytes;
		weightCount = weights;
		stateFormat = format;
	}

	/* Checks of the tensors' shapes at load: each call notes the first problem
	 * and does nothing once there is one. */
	class ShapeCheck {
	public:
		static constexpr int ANY = -1;

		ShapeCheck(const NetworkFile& file, std::string kind) : file(file), kind(std::move(kind)) {}

		/* A tensor of `rows` (at least `minRows`) by `columns`; ANY for either. */
		const Tensor* Need(const std::string& tensorName, int rows, int columns, int minRows = 1)
		{
			if (!problem.empty()) {
				return nullptr;
			}
			const auto found = file.tensors.find(tensorName);
			if (found == file.tensors.end()) {
				problem = "the " + kind + " file has no tensor " + tensorName;
				return nullptr;
			}
			const Tensor& tensor = found->second;
			const bool matrix = tensor.shape.size() == 2;
			if ((columns != ANY && (!matrix || tensor.Columns() != columns)) || (rows != ANY && tensor.Rows() != rows)
				|| tensor.Rows() < minRows) {
				std::string shape;
				for (int dimension : tensor.shape) {
					shape += (shape.empty() ? "" : " x ") + std::to_string(dimension);
				}
				problem = "tensor " + tensorName + " is " + shape + ", not "
					+ (rows == ANY ? "at least " + std::to_string(minRows) : std::to_string(rows)) + " x "
					+ (columns == ANY ? "any" : std::to_string(columns));
				return nullptr;
			}
			return &tensor;
		}

		/* A vector of `length` (ANY for any). */
		const Tensor* VectorOf(const std::string& tensorName, int length)
		{
			const Tensor* tensor = Need(tensorName, length, ANY);
			if (tensor != nullptr && tensor->shape.size() != 1) {
				problem = "tensor " + tensorName + " is not a vector";
				return nullptr;
			}
			return tensor;
		}

		/* A layer y = W x + b with input `columns` wide (and `rows` rows unless
		 * ANY); its rows, -1 when it is not right. */
		int Layer(const std::string& prefix, int columns, int rows = ANY)
		{
			const Tensor* weight = Need(prefix + ".weight", rows, columns);
			if (weight == nullptr) {
				return -1;
			}
			VectorOf(prefix + ".bias", weight->Rows());
			return problem.empty() ? weight->Rows() : -1;
		}

		void Fail(const std::string& text)
		{
			if (problem.empty()) {
				problem = text;
			}
		}

		bool Ok() const { return problem.empty(); }
		const std::string& Problem() const { return problem; }

	private:
		const NetworkFile& file;
		std::string kind;
		std::string problem;
	};

	const Tensor& Get(const std::string& tensorName) const { return tensors.at(tensorName); }
	bool Has(const std::string& tensorName) const { return tensors.count(tensorName) > 0; }

	/* Eight running sums, one per lane, so that the compiler can keep them in vector
	 * registers: a single sum is a chain of dependent additions that it may not reorder
	 * without -ffast-math. The sums are added in a fixed order, so the result does not
	 * depend on the compiler, but differs from one sum in the last bits. */
	static float Dot(const float* first, const float* second, int size)
	{
		constexpr int LANES = 8;
		float sums[LANES] = {};
		int index = 0;
		for (; index + LANES <= size; index += LANES) {
			for (int lane = 0; lane < LANES; ++lane) {
				sums[lane] += first[index + lane] * second[index + lane];
			}
		}
		float sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
		for (; index < size; ++index) {
			sum += first[index] * second[index];
		}
		return sum;
	}

	/* y = W x + b of the layer `layer` (its .weight and .bias). */
	std::vector<float> Linear(const std::string& layer, const std::vector<float>& input) const
	{
		const Tensor& weight = Get(layer + ".weight");
		const Tensor& bias = Get(layer + ".bias");
		std::vector<float> output(weight.Rows());
		LinearInto(weight, bias, input.data(), output.data());
		return output;
	}

	static void LinearInto(const Tensor& weight, const Tensor& bias, const float* input, float* output)
	{
		const int columns = weight.Columns();
		for (int row = 0; row < weight.Rows(); ++row) {
			output[row] = bias.data[row] + Dot(weight.data + static_cast<std::size_t>(row) * columns, input, columns);
		}
	}

	/* The layer norm of the layer `layer` (its .weight and .bias) over the `size`
	 * numbers at `input`, into `output`: as torch.nn.LayerNorm with its epsilon. */
	static void LayerNormInto(const Tensor& weight, const Tensor& bias, const float* input, float* output, int size)
	{
		double sum = 0.0;
		for (int index = 0; index < size; ++index) {
			sum += input[index];
		}
		const double mean = sum / size;
		double squares = 0.0;
		for (int index = 0; index < size; ++index) {
			squares += (input[index] - mean) * (input[index] - mean);
		}
		const float scale = static_cast<float>(1.0 / std::sqrt(squares / size + 1e-5));
		const float centre = static_cast<float>(mean);
		for (int index = 0; index < size; ++index) {
			output[index] = (input[index] - centre) * scale * weight.data[index] + bias.data[index];
		}
	}

	static std::vector<float> Relu(std::vector<float> values)
	{
		for (float& value : values) {
			value = std::max(value, 0.f);
		}
		return values;
	}

	/* The two layers of a per-entity network, into `output`. */
	void Mlp(const std::string& prefix, const std::vector<float>& input, float* output) const
	{
		const Tensor& first = Get(prefix + ".0.weight");
		std::vector<float> hidden(first.Rows());
		LinearInto(first, Get(prefix + ".0.bias"), input.data(), hidden.data());
		for (float& value : hidden) {
			value = std::max(value, 0.f);
		}
		LinearInto(Get(prefix + ".2.weight"), Get(prefix + ".2.bias"), hidden.data(), output);
	}

	/* The keys of the layer `layer` of every slot present, zeros for the others. */
	void Keys(const std::string& layer, const std::vector<float>& encodedRows, const bool* present, int slots, int entity,
		std::vector<float>& keys) const
	{
		const Tensor& weight = Get(layer + ".weight");
		const Tensor& bias = Get(layer + ".bias");
		keys.assign(static_cast<std::size_t>(slots) * weight.Rows(), 0.f);
		for (int slot = 0; slot < slots; ++slot) {
			if (present[slot]) {
				LinearInto(weight, bias, &encodedRows[static_cast<std::size_t>(slot) * entity],
					&keys[static_cast<std::size_t>(slot) * weight.Rows()]);
			}
		}
	}

	static void Append(std::vector<float>& to, const std::vector<float>& values)
	{
		to.insert(to.end(), values.begin(), values.end());
	}

	static void AppendRow(std::vector<float>& to, const Tensor& embedding, int row)
	{
		const int columns = embedding.Columns();
		const float* start = embedding.data + static_cast<std::size_t>(row) * columns;
		to.insert(to.end(), start, start + columns);
	}

	/* An offset as reason8.policy.network._offsets reads it: x, z, distance and its
	 * logarithm, in thousands of map units. */
	static void AppendOffsets(std::vector<float>& to, float dx, float dz)
	{
		const float x = dx / network::DISTANCE_SCALE;
		const float z = dz / network::DISTANCE_SCALE;
		const float distance = std::sqrt(x * x + z * z);
		to.push_back(x);
		to.push_back(z);
		to.push_back(distance);
		to.push_back(std::log1p(distance * 10.f));
	}

	/* Mean and maximum over the entities present, zeros when none is. */
	static void Pool(std::vector<float>& to, const std::vector<float>& encodedRows, const bool* present, int slots, int entity)
	{
		std::vector<float> sum(entity, 0.f);
		std::vector<float> largest(entity, -std::numeric_limits<float>::infinity());
		int count = 0;
		for (int slot = 0; slot < slots; ++slot) {
			if (!present[slot]) {
				continue;
			}
			++count;
			for (int index = 0; index < entity; ++index) {
				const float value = encodedRows[static_cast<std::size_t>(slot) * entity + index];
				sum[index] += value;
				largest[index] = std::max(largest[index], value);
			}
		}
		for (int index = 0; index < entity; ++index) {
			to.push_back(count > 0 ? sum[index] / count : 0.f);
		}
		for (int index = 0; index < entity; ++index) {
			to.push_back(count > 0 ? largest[index] : 0.f);
		}
	}

	std::vector<float> floats;
	std::unordered_map<std::string, Tensor> tensors;

private:
	std::size_t bytes = 0;
	std::size_t weightCount = 0;
	int stateFormat = network::SNAPSHOT_STATE_FORMAT;
};

}  // namespace reason8

#endif  // REASON8_NETWORK_H

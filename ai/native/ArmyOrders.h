/* Reason8 network that decides the player's orders to the army, format
 * reason8.army-general/4 (tools/export_army_orders.py,
 * docs/reference/army-general-file.md). GPL-2.0-or-later.
 *
 * Two graphs: the body reads the grid of inputs and answers whether the player
 * reorders now, the main target's log-probability per cell and the features;
 * the destinations graph turns the features and the main target's cell the
 * player chose into each class's log-share per cell. The player runs the body
 * at every step and the destinations only when it reorders. */

#ifndef REASON8_ARMY_ORDERS_H
#define REASON8_ARMY_ORDERS_H

#include "GeneralInputs.h"
#include "OnnxModel.h"
#include "Sha256.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace reason8 {

class ArmyOrders {
public:
	static constexpr const char* FORMAT = "reason8.army-general/4";

	/* Whether the body reads, after the manifest's channels, where the player's
	 * orders send each class (the manifest's `headed`). */
	bool Headed() const { return headed; }

	/* What the body answers for a batch of moments, each row's values one after
	 * the other. Only `Read` makes one, so its features fit the destinations. */
	class Reading {
	public:
		std::int64_t Batch() const { return batch; }
		/* The logits that the player reorders now, one per moment. */
		std::span<const float> When() const { return when; }
		/* batch x CELLS, minus infinity off the map. */
		std::span<const float> Plan() const { return plan; }
		std::span<const float> Features() const { return features; }

	private:
		friend class ArmyOrders;
		std::int64_t batch = 0;
		std::vector<float> when;
		std::vector<float> plan;
		std::vector<float> features;
		std::vector<std::int64_t> featureShape;
	};

	/* The two graphs of the folder its manifest names, from the bytes checked
	 * against the SHA-256 the manifest gives, and the number of channels the
	 * body reads; false with `error`, the network unchanged, when the manifest is
	 * not this format's, a file is not the one it names, or a graph has other
	 * inputs or outputs. */
	bool Load(const std::string& folder, const Json::Value& manifest, std::string& error) try
	{
		if (!manifest.isObject() || !manifest["format"].isString() || manifest["format"].asString() != FORMAT
			|| !manifest["answers"].isString() || manifest["answers"].asString() != "orders") {
			error = std::string("not an army orders network of format ") + FORMAT;
			return false;
		}
		if (!SameNames(manifest["classes"], general::PLACED_CLASS_NAMES)
			&& !SameNames(manifest["classes"], general::CLASS_NAMES)) {
			error = "the network places other classes than this library's";
			return false;
		}
		const Json::Value& readsHeaded = manifest["headed"];
		if (!readsHeaded.isNull() && !readsHeaded.isBool()) {
			error = "the manifest's headed is not true or false";
			return false;
		}
		std::int64_t readChannels = 0;
		for (const char* group : {"cells", "static", "global"}) {
			const Json::Value& names = manifest["channels"][group];
			if (!names.isArray()) {
				error = std::string("the manifest lists no ") + group + " channels";
				return false;
			}
			readChannels += names.size();
		}
		OnnxModel loadedBody, loadedDestinations;
		if (!LoadGraph(folder, manifest["networks"], "body", BODY_INPUTS, BODY_OUTPUTS, loadedBody, error)
			|| !LoadGraph(folder, manifest["networks"], "destinations", DESTINATION_INPUTS, DESTINATION_OUTPUTS,
				loadedDestinations, error)) {
			return false;
		}
		body = std::move(loadedBody);
		destinations = std::move(loadedDestinations);
		classes = static_cast<std::int64_t>(manifest["classes"].size());
		headed = readsHeaded.isBool() && readsHeaded.asBool();
		// a network that reads where the army is headed has a plane per class after
		// the channels (general::HeadedShares)
		channels = readChannels + (headed ? classes : 0);
		return true;
	} catch (const std::exception& exception) {
		error = std::string("invalid army orders manifest: ") + exception.what();
		return false;
	}

	/* The body's answers for `batch` moments of the manifest's channels; false with
	 * `error` when the inputs do not hold `batch` whole moments, the body fails, or
	 * it answers in another shape, with a non-finite value or with a plan that gives
	 * a cell off the map a chance. */
	bool Read(std::span<const float> inputs, std::span<const std::uint8_t> onMap, std::int64_t batch, Reading& reading,
		std::string& error) const
	{
		if (!WholeMoments(batch, onMap.size(), static_cast<std::size_t>(general::CELLS))
			|| !WholeMoments(batch, inputs.size(), static_cast<std::size_t>(channels * general::CELLS))) {
			error = "the inputs or the map are not those of " + std::to_string(batch) + " moments";
			return false;
		}
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> shapes;
		if (!body.Run({View("inputs", inputs, {batch, channels, general::SIDE, general::SIDE}),
						  Mask("on_map", onMap, {batch, general::CELLS})},
				{"when", "plan", "features"}, outputs, error, &shapes)) {
			return false;
		}
		const std::vector<std::int64_t>& features = shapes[2];
		if (shapes[0] != std::vector<std::int64_t>{batch} || shapes[1] != std::vector<std::int64_t>{batch, general::CELLS}
			|| features.size() != 4 || features[0] != batch || features[1] <= 0 || features[2] != general::SIDE
			|| features[3] != general::SIDE) {
			error = "the body answers in another shape";
			return false;
		}
		if (!AllFinite(outputs[0]) || !AllFinite(outputs[2])) {
			error = "the body answers a non-finite chance or feature";
			return false;
		}
		if (!ValidRows(outputs[1], onMap, batch)) {
			error = "the plan gives a cell off the map a chance, or none to one on it";
			return false;
		}
		reading.batch = batch;
		reading.when = std::move(outputs[0]);
		reading.plan = std::move(outputs[1]);
		reading.features = std::move(outputs[2]);
		reading.featureShape = features;
		return true;
	}

	/* Each class's log-share per cell given each moment's main target `planCells`,
	 * batch x classes x CELLS, from the body's features of those moments; false
	 * with `error` when a target is not a cell of its moment's map. */
	bool Destinations(const Reading& reading, std::span<const std::int64_t> planCells,
		std::span<const std::uint8_t> onMap, std::vector<float>& logShares, std::string& error) const
	{
		const std::int64_t batch = reading.batch;
		if (batch <= 0 || static_cast<std::int64_t>(planCells.size()) != batch
			|| onMap.size() != static_cast<std::size_t>(batch) * general::CELLS) {
			error = "one main target and one map per moment the body read";
			return false;
		}
		for (std::size_t row = 0; row < planCells.size(); ++row) {
			const std::int64_t cell = planCells[row];
			if (cell < 0 || cell >= general::CELLS || !onMap[row * general::CELLS + static_cast<std::size_t>(cell)]) {
				error = "main target " + std::to_string(cell) + " is not a cell of its moment's map";
				return false;
			}
		}
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> shapes;
		if (!destinations.Run({View("features", std::span<const float>(reading.features), reading.featureShape),
								  View("plan_cell", planCells, {batch}), Mask("on_map", onMap, {batch, general::CELLS})},
				{"destinations"}, outputs, error, &shapes)) {
			return false;
		}
		if (shapes[0] != std::vector<std::int64_t>{batch, classes, general::CELLS}) {
			error = "the destinations answer in another shape";
			return false;
		}
		if (!ValidRows(outputs[0], onMap, batch)) {
			error = "a destination lies off the map, or a cell on it has none";
			return false;
		}
		logShares = std::move(outputs[0]);
		return true;
	}

private:
	static constexpr std::array<const char*, 2> BODY_INPUTS{"inputs", "on_map"};
	static constexpr std::array<const char*, 3> BODY_OUTPUTS{"when", "plan", "features"};
	static constexpr std::array<const char*, 3> DESTINATION_INPUTS{"features", "plan_cell", "on_map"};
	static constexpr std::array<const char*, 1> DESTINATION_OUTPUTS{"destinations"};

	template <std::size_t I, std::size_t O>
	static bool LoadGraph(const std::string& folder, const Json::Value& networks, const char* key,
		const std::array<const char*, I>& inputs, const std::array<const char*, O>& outputs, OnnxModel& graph,
		std::string& error)
	{
		static const Json::Value none;
		const Json::Value& entry = networks.isObject() ? networks[key] : none;
		if (!entry.isObject() || !entry["file"].isString() || !entry["sha256"].isString()
			|| !SameNames(entry["inputs"], inputs) || !SameNames(entry["outputs"], outputs)) {
			error = std::string("the manifest's ") + key + " network is not that of " + FORMAT;
			return false;
		}
		const std::string path = folder + "/" + entry["file"].asString();
		std::vector<char> bytes;
		if (!OnnxModel::Read(path, bytes, error)) {
			return false;
		}
		Sha256 hash;
		hash.Add(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
		if (hash.Hex() != entry["sha256"].asString()) {
			error = entry["file"].asString() + " is not the one its manifest names";
			return false;
		}
		if (!graph.Load(bytes, path, error)) {
			return false;
		}
		if (!std::ranges::equal(graph.InputNames(), inputs) || !std::ranges::equal(graph.OutputNames(), outputs)) {
			error = entry["file"].asString() + " has other inputs or outputs than its manifest names";
			return false;
		}
		return true;
	}

	/* `count` values hold exactly `batch` moments of `each`, and no product overflows. */
	static bool WholeMoments(std::int64_t batch, std::size_t count, std::size_t each)
	{
		if (batch <= 0 || each == 0 || static_cast<std::uint64_t>(batch) > count / each) {
			return false;
		}
		return static_cast<std::size_t>(batch) * each == count;
	}

	template <typename T>
	static OnnxModel::Input View(const char* name, std::span<const T> values, std::vector<std::int64_t> shape)
	{
		return {name, onnx_runtime::ElementType<T>(), values.data(), values.size_bytes(), std::move(shape)};
	}

	static OnnxModel::Input Mask(const char* name, std::span<const std::uint8_t> values, std::vector<std::int64_t> shape)
	{
		return {name, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, values.data(), values.size(), std::move(shape)};
	}

	static bool AllFinite(std::span<const float> values)
	{
		return std::ranges::all_of(values, [](float value) { return std::isfinite(value); });
	}

	/* Every row's log-probabilities finite on its own map and minus infinity off it. */
	static bool ValidRows(std::span<const float> values, std::span<const std::uint8_t> onMap, std::int64_t batch)
	{
		const std::size_t row = values.size() / static_cast<std::size_t>(batch);
		for (std::int64_t index = 0; index < batch; ++index) {
			const auto at = static_cast<std::size_t>(index);
			if (!general::ValidLogShares(values.subspan(at * row, row), onMap.subspan(at * general::CELLS, general::CELLS))) {
				return false;
			}
		}
		return true;
	}

	template <std::size_t N>
	static bool SameNames(const Json::Value& given, const std::array<const char*, N>& expected)
	{
		if (!given.isArray() || given.size() != N) {
			return false;
		}
		for (std::size_t index = 0; index < N; ++index) {
			const Json::Value& name = given[static_cast<Json::ArrayIndex>(index)];
			if (!name.isString() || name.asString() != expected[index]) {
				return false;
			}
		}
		return true;
	}

	OnnxModel body;
	OnnxModel destinations;
	std::int64_t channels = 0;
	std::int64_t classes = 0;
	bool headed = false;
};

}  // namespace reason8

#endif  // REASON8_ARMY_ORDERS_H

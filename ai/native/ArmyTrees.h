/* Reason8 decision trees for the risk of death (ADR 0006). GPL-2.0-or-later.
 *
 * Evaluates a file of tools/learned_retreat_train.py, format reason8.army-trees/1
 * (docs/research/learned-retreat.md): a binary logistic ensemble of
 * XGBoost trees. The sum starts at the base margin and adds each tree's leaf
 * in order, in single precision, as XGBoost does, so the margins are XGBoost's
 * to the bit. A split goes left when its input is below the threshold, or is
 * missing (NaN) and the split's default is left. */

#ifndef REASON8_ARMY_TREES_H
#define REASON8_ARMY_TREES_H

#include "json/json.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace reason8 {

inline const char* const ARMY_TREES_FORMAT = "reason8.army-trees/1";

class ArmyTrees {
public:
	/* Reads the file at `path`; on failure says why in `error`. */
	bool Load(const std::string& path, std::string& error)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file) {
			error = "cannot open " + path;
			return false;
		}
		std::stringstream text;
		text << file.rdbuf();
		Json::CharReaderBuilder builder;
		Json::Value document;
		std::string parseErrors;
		if (!Json::parseFromStream(builder, text, &document, &parseErrors)) {
			error = path + ": " + parseErrors;
			return false;
		}
		return Read(document, error);
	}

	/* Reads a parsed file; on failure keeps what was loaded before and says why. */
	bool Read(const Json::Value& document, std::string& error)
	{
		ArmyTrees loaded;
		try {
			if (!loaded.ReadFields(document, error)) {
				return false;
			}
		} catch (const std::exception& exception) {
			// jsoncpp throws when a value has the wrong type
			error = std::string("malformed trees: ") + exception.what();
			return false;
		}
		*this = std::move(loaded);
		return true;
	}

	/* The sum of the trees for one unit's inputs, in the order of `Inputs()`. NaN for a row
	 * of another width: the trees' splits may read any of their inputs. */
	float Margin(std::span<const float> row) const
	{
		if (row.size() != inputs.size()) {
			return std::numeric_limits<float>::quiet_NaN();
		}
		float margin = baseMargin;
		for (const Tree& tree : trees) {
			margin += tree.Leaf(row.data());
		}
		return margin;
	}

	/* The chance the unit dies, as XGBoost's logistic transform gives it. */
	float Probability(std::span<const float> row) const { return 1.0f / (1.0f + std::exp(-Margin(row))); }

	const std::string& Name() const { return name; }
	const std::vector<std::string>& Inputs() const { return inputs; }
	std::size_t TreeCount() const { return trees.size(); }

private:
	bool ReadFields(const Json::Value& document, std::string& error)
	{
		if (!document.isObject() || document["format"].asString() != ARMY_TREES_FORMAT) {
			error = "not a " + std::string(ARMY_TREES_FORMAT) + " file";
			return false;
		}
		if (document["objective"].asString() != "binary:logistic") {
			error = "unknown objective " + document["objective"].asString();
			return false;
		}
		name = document["name"].asString();
		if (!document["inputs"].isArray()) {
			error = "expected an array of input names";
			return false;
		}
		inputs.clear();
		for (const Json::Value& input : document["inputs"]) {
			inputs.push_back(input.asString());
		}
		if (!ReadFiniteFloat(document["base_margin"], baseMargin)
			|| !document["trees"].isArray() || document["trees"].empty()) {
			error = "expected a finite base margin and at least one tree";
			return false;
		}
		trees.clear();
		for (const Json::Value& given : document["trees"]) {
			Tree tree;
			const std::size_t count = given["feature"].size();
			if (count == 0) {
				error = "tree " + std::to_string(trees.size()) + " is empty";
				return false;
			}
			for (const char* field : {"threshold", "left", "right", "default_left", "leaf"}) {
				if (given[field].size() != count) {
					error = "tree " + std::to_string(trees.size()) + ": " + field + " has the wrong length";
					return false;
				}
			}
			tree.nodes.resize(count);
			for (Json::ArrayIndex index = 0; index < count; ++index) {
				Node& node = tree.nodes[index];
				node.feature = given["feature"][index].asInt();
				node.left = given["left"][index].asInt();
				node.right = given["right"][index].asInt();
				node.defaultLeft = given["default_left"][index].asBool();
				if (!ReadFiniteFloat(given["threshold"][index], node.threshold)
					|| !ReadFiniteFloat(given["leaf"][index], node.leaf)) {
					error = "expected finite tree thresholds and leaves";
					return false;
				}
				const bool split = node.feature >= 0;
				if (split
					&& (node.feature >= static_cast<int>(inputs.size()) || !IsChild(node.left, count, index)
						|| !IsChild(node.right, count, index))) {
					error = "tree " + std::to_string(trees.size()) + ": bad node " + std::to_string(index);
					return false;
				}
			}
			trees.push_back(std::move(tree));
		}
		return true;
	}

	struct Node {
		int feature = -1;  // -1 for a leaf
		float threshold = 0.f;
		int left = -1;
		int right = -1;
		bool defaultLeft = false;
		float leaf = 0.f;
	};

	struct Tree {
		std::vector<Node> nodes;

		float Leaf(const float* row) const
		{
			const Node* node = &nodes[0];
			while (node->feature >= 0) {
				const float value = row[node->feature];
				const bool lower = std::isnan(value) ? node->defaultLeft : value < node->threshold;
				node = &nodes[lower ? node->left : node->right];
			}
			return node->leaf;
		}
	};

	static bool ReadFiniteFloat(const Json::Value& value, float& out)
	{
		if (!value.isNumeric()) {
			return false;
		}
		const double raw = value.asDouble();
		if (!std::isfinite(raw) || std::fabs(raw) > static_cast<double>(std::numeric_limits<float>::max())) {
			return false;
		}
		out = static_cast<float>(raw);
		return true;
	}

	/* Children come after their parent, so every walk ends at a leaf. */
	static bool IsChild(int child, std::size_t count, Json::ArrayIndex parent)
	{
		return child > static_cast<int>(parent) && child < static_cast<int>(count);
	}

	std::string name;
	std::vector<std::string> inputs;
	float baseMargin = 0.f;
	std::vector<Tree> trees;
};

}  // namespace reason8

#endif  // REASON8_ARMY_TREES_H

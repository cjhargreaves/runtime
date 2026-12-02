#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "alias_table.h"
#include "engine_log.h"

namespace gitm {

// The engine-agnostic keys (data/signal_names.json), so one query reads the same signal from vLLM or SGLang.
// Every engine key has an entry: a signal both engines report has both sides, one only one engine reports has
// one side, so no engine-named key is stored (unmapped vLLM names excepted). The alias tables are untouched: they map an engine's own metric names onto its core keys.
//
// An engine side is a core key (stored under the shared key instead), {"info": core key, "label": name} (a
// value read from that info row's label), {"arg": name} (a value read from the server args), {"core": core key,
// ops...} (a core key reshaped before it is stored, see Ops), or {"rows": engine-log row key, "value": field}
// (that log row's field summed per window into a counter or a sum/count, or with "buckets" counted into a
// histogram with those bounds). An entry of shape "log" renames an
// engine-log row key ({"log": row key, "labels": {...}}). The "args" list renames server-args attributes to
// shared names; their row is stored as gen_ai.server.args, and an unlisted attribute loses its engine prefix.
// "allowed_args" lists, per engine, the server-args settings that may be stored (a name, or a prefix ending in ".*");
// anything else from the engine or --engine-config is dropped, so credentials never reach the store.
// "attributes" renames an engine's attribute names on every row it stores (after each entry's own ops); a null
// name drops the attribute.
class SignalNames {
public:
    struct LabelTo {
        std::string label;
        std::string to;  // the key, or the shared attribute name, the label's value is stored under
    };

    // What is done to a core key's rows before they are stored, in this order: series whose label value is not
    // listed dropped (`keep`: label -> values; checked on the engine's labels), label values mapped (`values`:
    // label -> engine value -> stored value; other values unchanged), label values coarsened
    // (`coarsen`, only "status_class": 200 -> 2xx), labels summed over (`sum_over`: the label is dropped and
    // rows that then match are added up), labels renamed (`labels`), values scaled (`scale`: gauges, counters,
    // histogram sums and bucket bounds), buckets dropped (`drop_buckets`: a histogram stored as sum/count).
    struct Ops {
        std::string key;  // the shared key
        double scale = 1;
        bool drop_buckets = false;
        std::map<std::string, std::string> labels;
        std::map<std::string, std::string> coarsen;
        std::set<std::string> sum_over;
        std::map<std::string, std::set<std::string>> keep;
        std::map<std::string, std::map<std::string, std::string>> values;

        bool merges() const { return !coarsen.empty() || !sum_over.empty(); }
        double value(double v) const { return v * scale; }
        bool kept(const std::map<std::string, std::string>& labels) const;
        std::map<std::string, std::string> attributes(const std::map<std::string, std::string>& in) const;
    };

    // An engine-log row field summed per window into `key`: a counter (the sum), a sum/count, or a histogram
    // (bucket rows with these bounds, cumulative as Prometheus's, plus the sum/count row).
    struct RowSource {
        std::string key;
        std::string value;  // the row's field, "value" for the row's own value, or "count" (1 per row)
        Shape shape;
        std::vector<std::pair<double, std::string>> buckets;  // upper bound and its `le` text, ending at +Inf
    };

    // A renamed engine-log row: its key and attribute names.
    struct LogName {
        std::string key;
        std::map<std::string, std::string> labels;
    };

    // Reads the entries for `table`'s engine; `log`, when given, is the engine's log table, which "rows" and
    // "log" sides are checked against (a row key it doesn't produce, or a field its row lacks). Throws std::runtime_error on an unreadable file, a key or an
    // args name listed twice, an engine key the table doesn't have, a shape that differs from the table's, or
    // an info side that names no info entry, an op the key's shape can't take, an unknown coarsening, or a shared or
    // value-row server arg that "allowed_args" doesn't allow.
    static SignalNames load(const std::filesystem::path& file, const AliasTable& table,
                            const EngineLogTable* log = nullptr);

    // Engine-named keys with no entry (alias core keys and log row keys under `<engine>.`), which would reach
    // the store under the engine's name.
    std::vector<std::string> unnamed(const AliasTable& table, const EngineLogTable* log) const;

    // The key `core_key` is stored under: its shared key, or itself when it has none.
    const std::string& stored_key(const std::string& core_key) const;
    // How `core_key`'s rows are reshaped, or null when they are only renamed (or not at all).
    const Ops* ops(const std::string& core_key) const;
    // The shared keys summed from an engine-log row key's rows.
    const std::vector<RowSource>& row_sources(const std::string& log_key) const;
    // How an engine-log row key is renamed, or null.
    const LogName* log_name(const std::string& log_key) const;
    // Value rows read from an info row's labels, and shared attributes taken from them, per info core key.
    const std::vector<LabelTo>& info_values(const std::string& info_key) const;
    const std::vector<LabelTo>& info_args(const std::string& info_key) const;
    // The key a server-args attribute's value is also stored under as a row, if any.
    std::optional<std::string> arg_value(const std::string& attribute) const;
    // Renames (or drops) the engine's attribute names in `a`, as "attributes" lists them.
    void shared_attributes(std::map<std::string, std::string>& a) const;
    // Whether a server-args setting (the engine's name) is on "allowed_args".
    bool arg_allowed(const std::string& attribute) const;
    // A server-args attribute's shared name, or the attribute without its `<engine>.` prefix when it has none.
    std::string arg_name(const std::string& attribute) const;

    static const std::string& args_key();  // gen_ai.server.args
    std::size_t size() const { return signals_; }  // signal entries with a side for this engine

private:
    std::size_t signals_ = 0;
    std::string engine_;
    std::unordered_map<std::string, std::string> generic_;              // engine core key -> shared key
    std::unordered_map<std::string, Ops> ops_;                          // engine core key -> reshaping
    std::unordered_map<std::string, std::vector<RowSource>> rows_;      // engine-log row key -> sums
    std::unordered_map<std::string, LogName> log_names_;                // engine-log row key -> rename
    std::map<std::string, std::optional<std::string>> attribute_names_;  // engine attribute -> shared, or drop
    std::set<std::string> allowed_args_;                                 // exact setting names
    std::vector<std::string> allowed_prefixes_;                          // from "<prefix>.*" entries, with the dot
    std::unordered_map<std::string, std::vector<LabelTo>> info_values_;  // info core key -> label -> key
    std::unordered_map<std::string, std::vector<LabelTo>> info_args_;    // info core key -> label -> attribute
    std::unordered_map<std::string, std::string> arg_values_;           // attribute -> key
    std::unordered_map<std::string, std::string> arg_names_;            // attribute -> shared attribute
};

}  // namespace gitm

// The text of the running conversation as a source of drafts: what followed the last tokens where they stood before.
#pragma once

#include "gl_config.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <vector>

namespace fnx::gl {

class CopySource {
public:
    // Begins a reply to `prompt`. Only what the last conversation did not hold is indexed.
    void start(const std::vector<int>& prompt) {
        const auto& have = index_.history();
        if (have.size() > prompt.size() || !std::equal(have.begin(), have.end(), prompt.begin())) index_.reset();
        index_.append(prompt.data() + index_.size(), prompt.size() - index_.size());
    }
    void add(int token) { index_.append(token); }
    CopyLookup lookup() {
        return [this](const int32_t* path, int n, int32_t* next) {
            int match = 0;
            return index_.propose_after(path, n, 1, next, &match) > 0 ? match : 0;
        };
    }

private:
    strata::spec::SuffixDrafter index_{3, 64};
};

}  // namespace fnx::gl

#pragma once

#include "drafter.hpp"
#include "gemma4.hpp"
#include "sampler.hpp"
#include "worker_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

namespace g4 {

struct DraftSettings {
    uint32_t most_tokens = 7;
    float least_chance = 0.55f;
};

class TextGenerator {
public:
    TextGenerator(Gemma4& model, Drafter* drafter, const DraftSettings& drafts, Sampler& sampler, WorkerPool& pool,
                  std::vector<uint32_t>& known_tokens)
        : model_(model), drafter_(drafter), drafts_(drafts), sampler_(sampler), pool_(pool), known_tokens_(known_tokens) {
        drafts_.most_tokens = std::min(drafts_.most_tokens, model.most_tokens_at_once() - 1);
        model_.keep_candidates(sampler.candidates_needed());
    }

    void read(const std::vector<uint32_t>& tokens) {
        known_tokens_.resize(model_.position());
        const uint32_t remembered = static_cast<uint32_t>(tokens.size()) - 1;
        model_.remember(tokens.data(), remembered, pool_);
        model_.read(&tokens.back(), 1, pool_);
        known_tokens_.insert(known_tokens_.end(), tokens.begin(), tokens.end());
        last_read_ = 0;
    }

    template <typename WantsMoreAfter, typename AfterPass>
    void generate(WantsMoreAfter&& wants_more_after, AfterPass&& after_pass) {
        const auto take = [&](uint32_t index) {
            last_token_ = choose_after(index);
            known_tokens_.push_back(last_token_);
            return wants_more_after(index, last_token_);
        };
        bool wants_more = take(last_read_);
        while (wants_more) {
            batch_.assign(1, last_token_);
            draft();
            const uint32_t batch_size = static_cast<uint32_t>(batch_.size());
            model_.read(batch_.data(), batch_size, pool_);
            last_read_ = 0;
            wants_more = take(0);
            while (wants_more && last_read_ + 1 < batch_size && batch_[last_read_ + 1] == last_token_) {
                wants_more = take(++last_read_);
            }
            model_.forget_last(batch_size - 1 - last_read_);
            ++passes_by_accepted_[last_read_];
            after_pass(last_read_, drafted_);
        }
    }

    uint32_t most_drafted_tokens() const { return drafter_ ? drafts_.most_tokens : 0; }
    uint32_t drafted_count() const { return drafted_count_; }
    double draft_seconds() const { return draft_seconds_; }
    const std::array<uint32_t, kMostTokensAtOnce>& passes_by_accepted() const { return passes_by_accepted_; }

private:
    uint32_t choose_after(uint32_t index) {
        const NextToken& next = model_.next_after(index, pool_);
        return sampler_.is_greedy() ? next.token : sampler_.pick(model_.candidates_after(index));
    }

    void draft() {
        drafted_.clear();
        if (most_drafted_tokens() == 0) return;
        const auto started = std::chrono::steady_clock::now();
        drafter_->draft(model_, last_token_, model_.hidden_after(last_read_), drafts_.most_tokens, drafts_.least_chance,
                        drafted_, pool_);
        for (const DraftedToken& guess : drafted_) batch_.push_back(guess.token);
        drafted_count_ += static_cast<uint32_t>(drafted_.size());
        draft_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    Gemma4& model_;
    Drafter* drafter_;
    DraftSettings drafts_;
    Sampler& sampler_;
    WorkerPool& pool_;
    std::vector<uint32_t>& known_tokens_;
    std::vector<DraftedToken> drafted_;
    std::vector<uint32_t> batch_;
    std::array<uint32_t, kMostTokensAtOnce> passes_by_accepted_{};
    uint32_t last_token_ = 0;
    uint32_t last_read_ = 0;
    uint32_t drafted_count_ = 0;
    double draft_seconds_ = 0;
};

}

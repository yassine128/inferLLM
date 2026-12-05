// tokenizer.hpp
#pragma once

#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inferllm {
class Tokenizer {
public:
    Tokenizer(const std::string& vocabPath, const std::string& mergesPath);
    std::vector<int> encode(const std::string& prompt) const;
    std::string decode(const std::vector<int>& ids) const;

private:
    std::unordered_map<std::string, int> tokenToId_;
    std::unordered_map<int, std::string> idToToken_;
    std::map<std::pair<std::string, std::string>, int> merges_;

    void loadVocab(const std::string& path);
    void loadMerges(const std::string& path);
    std::vector<std::string> applyRegex(const std::string& prompt) const;
    std::vector<std::vector<std::string>> byteLevelEncoding(const std::vector<std::string>& chunks) const;
    std::vector<std::string> applyMergedRules(std::vector<std::string> symbols) const;
    std::vector<int> vocabularyLookup(const std::vector<std::string>& tokens) const;
};
}
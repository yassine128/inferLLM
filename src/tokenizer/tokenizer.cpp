#include <inferllm/tokenizer/tokenizer.hpp>
#include <nlohmann/json.hpp>

#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

namespace inferllm {

namespace {
std::array<uint32_t, 256> byteToCodepoint() {
    std::array<uint32_t, 256> cp{};
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        cp[b] = printable ? static_cast<uint32_t>(b) : 256 + extra++;
    }
    return cp;
}
}

Tokenizer::Tokenizer(const std::string& vocabPath, const std::string& mergesPath) {
    loadVocab(vocabPath);
    loadMerges(mergesPath);
}

void Tokenizer::loadVocab(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) throw std::runtime_error("Cannot open vocab file: " + path);

    json data = json::parse(file);
    for (const auto& [token, value] : data.items()) {
        int id = value.get<int>();
        tokenToId_[token] = id;
        idToToken_[id] = token;
    }
}

void Tokenizer::loadMerges(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) throw std::runtime_error("Cannot open merges file: " + path);

    std::string line;
    std::getline(file, line);
    int rank = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto space = line.find(' ');
        if (space == std::string::npos) throw std::runtime_error("Malformed merge line: " + line);
        merges_[{line.substr(0, space), line.substr(space + 1)}] = rank++;
    }
}

std::vector<int> Tokenizer::encode(const std::string& prompt) const {
    std::vector<int> ids;
    for (const auto& symbols : byteLevelEncoding(applyRegex(prompt))) {
        const auto chunkIds = vocabularyLookup(applyMergedRules(symbols));
        ids.insert(ids.end(), chunkIds.begin(), chunkIds.end());
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    const auto cp = byteToCodepoint();
    std::unordered_map<uint32_t, unsigned char> codepointToByte;
    for (int b = 0; b < 256; ++b) codepointToByte[cp[b]] = static_cast<unsigned char>(b);

    std::string out;
    for (int id : ids) {
        const std::string& tok = idToToken_.at(id);
        for (size_t i = 0; i < tok.size();) {
            unsigned char c = tok[i];
            uint32_t code;
            if (c < 0x80) {
                code = c;
                i += 1;
            } else {
                code = ((c & 0x1F) << 6) | (static_cast<unsigned char>(tok[i + 1]) & 0x3F);
                i += 2;
            }
            out += static_cast<char>(codepointToByte.at(code));
        }
    }
    return out;
}

std::vector<std::string> Tokenizer::applyRegex(const std::string& prompt) const {
    auto kindOf = [](unsigned char c) {
        if (std::isalpha(c)) return 0;
        if (std::isdigit(c)) return 1;
        if (std::isspace(c)) return 2;
        return 3;
    };
    static const char* contractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};

    std::vector<std::string> chunks;
    const size_t n = prompt.size();
    size_t i = 0;

    while (i < n) {
        const size_t start = i;

        bool matched = false;
        for (const char* con : contractions) {
            const size_t len = std::char_traits<char>::length(con);
            if (prompt.compare(i, len, con) == 0) {
                i += len;
                matched = true;
                break;
            }
        }
        if (matched) {
            chunks.push_back(prompt.substr(start, i - start));
            continue;
        }

        size_t j = i;
        if (prompt[j] == ' ' && j + 1 < n) j++;
        const int kind = kindOf(prompt[j]);
        if (kind != 2) {
            size_t k = j;
            while (k < n && kindOf(prompt[k]) == kind) k++;
            i = k;
            chunks.push_back(prompt.substr(start, i - start));
            continue;
        }

        size_t k = i;
        while (k < n && kindOf(prompt[k]) == 2) k++;
        if (k < n && k - i > 1) k--;  // leave last space for the next word
        i = k;
        chunks.push_back(prompt.substr(start, i - start));
    }
    return chunks;
}

std::vector<std::vector<std::string>> Tokenizer::byteLevelEncoding(
        const std::vector<std::string>& chunks) const {
    const auto codepoint = byteToCodepoint();
    std::vector<std::vector<std::string>> out;
    out.reserve(chunks.size());

    for (const auto& chunk : chunks) {
        std::vector<std::string> symbols;
        symbols.reserve(chunk.size());
        for (unsigned char byte : chunk) {
            const uint32_t cp = codepoint[byte];
            std::string sym;
            if (cp < 0x80) {
                sym += static_cast<char>(cp);
            } else {
                sym += static_cast<char>(0xC0 | (cp >> 6));
                sym += static_cast<char>(0x80 | (cp & 0x3F));
            }
            symbols.push_back(std::move(sym));
        }
        out.push_back(std::move(symbols));
    }
    return out;
}

std::vector<std::string> Tokenizer::applyMergedRules(std::vector<std::string> symbols) const {
    while (symbols.size() > 1) {
        auto best = merges_.end();
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            auto it = merges_.find({symbols[i], symbols[i + 1]});
            if (it != merges_.end() && (best == merges_.end() || it->second < best->second)) {
                best = it;
            }
        }
        if (best == merges_.end()) break;

        const std::string first = best->first.first;
        const std::string second = best->first.second;

        std::vector<std::string> merged;
        merged.reserve(symbols.size());
        for (size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == first && symbols[i + 1] == second) {
                merged.push_back(first + second);
                i += 2;
            } else {
                merged.push_back(symbols[i]);
                i += 1;
            }
        }
        symbols = std::move(merged);
    }
    return symbols;
}

std::vector<int> Tokenizer::vocabularyLookup(const std::vector<std::string>& tokens) const {
    std::vector<int> ids;
    ids.reserve(tokens.size());
    for (const auto& token : tokens) ids.push_back(tokenToId_.at(token));
    return ids;
}

}  // namespace inferllm
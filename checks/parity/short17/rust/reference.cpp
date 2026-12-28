// Standalone cross-language fixture generator. The Rust code does not link this file.
// stdout is two consecutive records [y][common incl. y][index][paths 1..N].
#include "../selective.hpp"
#include "../direct_fixture.hpp"
#include <charconv>
#include <string_view>

namespace {
using namespace sp17;
word parse(std::string_view s) {
    word out = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, out);
    require(result.ec == std::errc{} && result.ptr == end);
    return out;
}
void emit(const Bytes& bytes) {
    std::cout.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    require(bool(std::cout));
}
}

int main(int argc, char** argv) try {
    using namespace sp17;
    if (argc < 9 || (argc - 9) % 3) {
        std::cerr << "usage: reference G W hidden fanin N L B u [expansion radix u]...\n";
        return 2;
    }
    const word G = parse(argv[1]);
    const direct::Fixture f(G, parse(argv[2]), parse(argv[3]), parse(argv[4]));
    const auto c = f.compile();
    const word N = parse(argv[5]);
    direct::Plan a{N, parse(argv[6]), parse(argv[7]), parse(argv[8]), {}, N, 4, true};
    for (int j = 9; j < argc; j += 3)
        a.layers.push_back({parse(argv[j]), parse(argv[j + 1]), parse(argv[j + 2])});
    a.differences = true;
    a.quadpack = a.layers.empty();
    a.validate(c);

    State x(G);
    std::iota(x.begin(), x.end(), word(7));
    const selective::Layout layout(G, N);
    for (unsigned segment = 0; segment < 2; ++segment) {
        const auto doc = selective::prove(c, a, x, true);
        const auto y = f.run(x, N);
        require(doc.cache.size() == layout.private_bytes);
        require(std::memcmp(y.data(), doc.common.data(), 8 * G) == 0);
        require(selective::verify(c, a, x, true, N, y, doc.proof(c, a, N)));
        std::cout.write(reinterpret_cast<const char*>(y.data()), 8 * G);
        emit(doc.common);
        emit(doc.cache);
        Bytes path;
        for (word t = 1; t <= N; ++t) {
            path.clear();
            selective::disclose(layout, doc.cache, std::min(t, N-1), path);
            emit(path);
        }
        x = y;
    }
    std::cout.flush();
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}

// Compile against the patched HavenCore header with the commands in README.md.
#include "matrix_window.h"
#include <cassert>
#include <limits>

int main()
{
    MatrixWindow window;
    assert(!window.Deposit(1, 100));
    assert(!window.Deposit(1, 200));
    assert(window.Deposit(2, 3100)); // Includes the exact three-second boundary.
    assert(!window.Deposit(2, 3100));
    assert(!window.Deposit(1, 6101));
    assert(!window.Deposit(2, 6102)); // Late pair was consumed.
    window = {};
    assert(!window.Deposit(1, 6103)); // Wipe discarded the preceding right deposit.
    assert(window.Deposit(2, 6103));
    assert(!window.Deposit(2, std::numeric_limits<std::uint32_t>::max() - 500));
    assert(window.Deposit(1, 499)); // World tick wraps about every 50 days.
}

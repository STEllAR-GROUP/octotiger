#pragma once

namespace octotiger::multigrid::detail {
// Each block advances until it reaches an unfinished MPI request. Visiting the
// other local blocks posts the matching operations without one thread per block.
template <class T>
class VirtualProcess {
    int instruction = 0;
protected:
    using ifunc_t = void (T::*)(int);
    int get_instruction_pointer() const { return instruction; }
    void set_instruction_pointer(int value) { instruction = value; }
    void inc_instruction_pointer() { ++instruction; }

    template <class Block>
    static void run_program(Block* const* blocks, int count, ifunc_t const* stages, int end) {
        for (int i = 0; i < count; ++i) static_cast<T*>(blocks[i])->instruction = 0;
        bool pending;
        do {
            pending = false;
            for (int i = 0; i < count; ++i) {
                T* block = static_cast<T*>(blocks[i]);
                while (block->instruction < end) {
                    int current = block->instruction;
                    (block->*stages[current])(0);
                    if (block->instruction == current) {
                        pending = true;
                        break;
                    }
                }
            }
        } while (pending);
    }
};
}

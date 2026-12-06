#include "CUDASmith/TinyProgramGenerator.h"

#include <ostream>
#include <vector>

#include "CUDASmith/CUDAOptions.h"
#include "random.h"

extern bool g_FCBoff;

namespace CUDASmith {
namespace {

// Hard limits: one scalar local, four live updates, three EMI leaves, one
// output store, expression depth one, conditional depth one, no loops/types.
// Complete output is at most 24 lines, including comments and blank lines.
const unsigned int kMaxLiveUpdates = 3;  // Plus one update after the EMI region.
const unsigned int kMaxEMIUpdates = 3;
const unsigned int kMaxInitialValue = 31;
const unsigned int kMaxOperand = 9;

struct Update {
  char op;
  unsigned int operand;

  long Apply(long value) const {
    switch (op) {
      case '+': return value + operand;
      case '*': return value * operand;
      default: return value ^ operand;
    }
  }

  void Output(std::ostream& out, const char* indent) const {
    out << indent << "value " << op << "= " << operand << "L;\n";
  }
};

}  // namespace

void GenerateTinyProgram(std::ostream& out, unsigned long seed) {
  // Finish ALL generation before pruning. Neither probabilities nor --emi 0
  // may affect the live computation or the random choices that produce it.
  const long initial_value = 1 + rnd_upto(kMaxInitialValue);
  std::vector<Update> live;
  const unsigned int live_count = 1 + rnd_upto(kMaxLiveUpdates);
  const char ops[] = {'+', '*', '^'};
  for (unsigned int i = 0; i < live_count; ++i) {
    const char op = ops[rnd_upto(3)];
    live.push_back({op, 1 + rnd_upto(kMaxOperand)});
  }
  std::vector<Update> dead;
  const unsigned int dead_count = 1 + rnd_upto(kMaxEMIUpdates);
  for (unsigned int i = 0; i < dead_count; ++i)
    dead.push_back({'+', 1 + rnd_upto(kMaxOperand)});
  const Update suffix = {'+', 1 + rnd_upto(kMaxOperand)};

  // Even the guard-true path is bounded below 100000: positive small operands,
  // at most three multiplications by nine, and no division or shifts.
  long expected = initial_value;
  for (const Update& update : live) expected = update.Apply(expected);
  expected = suffix.Apply(expected);

  out << "// CUDAsmith --tiny; Seed: " << seed << "\n"
      << "// Launch: entry<<<1, 1>>> (one block, one thread).\n"
      << "// result: one Linux 64-bit long (8 bytes); no initialization needed.\n";
  if (CUDAOptions::emi()) {
    out << "// emi_input: two 32-bit ints; initialize emi_input[i] = 1024 - i\n"
        << "// for i = 0, 1, i.e. {1024, 1023}; the '<' guard is false.\n";
  }
  out << "// Expected result[0]: " << expected << "\n"
      << "static_assert(sizeof(long) == 8, \"Requires a Linux 64-bit long\");\n"
      << "static_assert(sizeof(int) == 4, \"Requires 32-bit int\");\n\n"
      << "extern \"C\" __global__ void entry(long* result";
  if (CUDAOptions::emi()) out << ", int* emi_input";
  out << ") {\n"
      << "    long value = " << initial_value << "L;\n";
  for (const Update& update : live) update.Output(out, "    ");
  if (CUDAOptions::emi()) {
    out << "    // EMI region 0 begin (dead for documented inputs)\n";
    if (!g_FCBoff) {
      out << "    if (emi_input[0] < emi_input[1]) {\n";
      for (const Update& update : dead) {
        // As in StatementEMI::PruneBlock, only leaves are eligible here.
        // No nested compounds exist to delete or lift; retain the outer guard.
        if (!rnd_flipcoin(CUDAOptions::emi_p_leaf()))
          update.Output(out, "        ");
      }
      out << "    }\n";
    }
    out << "    // EMI region 0 end\n";
  }
  suffix.Output(out, "    ");
  out << "    result[0] = value;\n"
      << "}\n";
}

}  // namespace CUDASmith

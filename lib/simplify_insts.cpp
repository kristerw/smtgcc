// This file contains peephole optimizations and constant folding.
// We do not want to optimize "everything" in this optimization pass as
// that risks introducing new bugs/hiding GCC bugs. Instead, we aim to
// just eliminate common cases where our translations from GIMPLE introduce
// lots of extra instructions. For example, the UB checks for constant
// shift amount, or constant pointer arithmetic.

#include <algorithm>
#include <cassert>
#include <functional>

#include "smtgcc.h"

namespace smtgcc {

namespace {

class Simplify {
  Inst *inst;
  Simplify_config *config;

public:
  Simplify(Inst *inst, Simplify_config *config)
    : inst{inst}, config{config}
  {}
  Inst *simplify();
  Inst *simplify_over_ite_arg();

private:
  Inst *value_inst(unsigned __int128 value, uint32_t bitsize);
  Inst *build_inst(Op op, Inst *arg1);
  Inst *build_inst(Op op, Inst *arg1, Inst *arg2);
  Inst *build_inst(Op op, Inst *arg1, uint32_t arg2_val);
  Inst *build_inst(Op op, Inst *arg1, Inst *arg2, Inst *arg3);
  Inst *build_inst(Op op, Inst *arg1, uint32_t arg2_val, uint32_t arg3_val);

  Inst *simplify_add();
  Inst *simplify_and();
  Inst *simplify_ashr();
  Inst *simplify_concat();
  Inst *simplify_eq();
  Inst *simplify_ne();
  Inst *simplify_extract();
  Inst *simplify_lshr();
  Inst *simplify_mov();
  Inst *simplify_mul();
  Inst *simplify_neg();
  Inst *simplify_not();
  Inst *simplify_or();
  Inst *simplify_sadd_overflow();
  Inst *simplify_s2f();
  Inst *simplify_u2f();
  Inst *simplify_feq();
  Inst *simplify_fne();
  Inst *simplify_sext();
  Inst *simplify_sle();
  Inst *simplify_slt();
  Inst *simplify_ite();
  Inst *simplify_ite_ub();
  Inst *simplify_shl();
  Inst *simplify_smul_overflow();
  Inst *simplify_ssub_overflow();
  Inst *simplify_sub();
  Inst *simplify_ule();
  Inst *simplify_ult();
  Inst *simplify_xor();
  Inst *simplify_zext();

  Inst *gen_ite_of_op(Inst *cond, Inst *val1, Inst *val2, bool(*pred)(Inst*, Inst*), const std::function<Inst *(Inst *, Inst *)>& gen, std::map<Inst*,Inst*>& cache);
};

Inst *Simplify::value_inst(unsigned __int128 value, uint32_t bitsize)
{
  return inst->bb->value_inst(value, bitsize);
}

Inst *Simplify::build_inst(Op op, Inst *arg1)
{
  if (config)
    return config->build_inst(op, arg1);
  Inst *new_inst = create_inst(op, arg1);
  new_inst->insert_before(inst);
  return simplify_inst(new_inst, config);
}

Inst *Simplify::build_inst(Op op, Inst *arg1, Inst *arg2)
{
  if (config)
    return config->build_inst(op, arg1, arg2);
  Inst *new_inst = create_inst(op, arg1, arg2);
  new_inst->insert_before(inst);
  return simplify_inst(new_inst, config);
}

Inst *Simplify::build_inst(Op op, Inst *arg1, uint32_t arg2_val)
{
  Inst *arg2 = arg1->bb->value_inst(arg2_val, 32);
  return build_inst(op, arg1, arg2);
}

Inst *Simplify::build_inst(Op op, Inst *arg1, Inst *arg2, Inst *arg3)
{
  if (config)
    return config->build_inst(op, arg1, arg2, arg3);
  Inst *new_inst = create_inst(op, arg1, arg2, arg3);
  new_inst->insert_before(inst);
  return simplify_inst(new_inst, config);
}

Inst *Simplify::build_inst(Op op, Inst *arg1, uint32_t arg2_val, uint32_t arg3_val)
{
  Inst *arg2 = arg1->bb->value_inst(arg2_val, 32);
  Inst *arg3 = arg1->bb->value_inst(arg3_val, 32);
  return build_inst(op, arg1, arg2, arg3);
}

bool is_nbit_value(Inst *inst, uint32_t bitsize)
{
  if (inst->op != Op::VALUE)
    return false;

  unsigned __int128 c = inst->value();
  uint32_t shift = 128 - bitsize;
  unsigned __int128 t = (c << shift) >> shift;
  return c == t;
}

bool is_nbit_signed_value(Inst *inst, uint32_t bitsize)
{
  if (inst->op != Op::VALUE)
    return false;

  __int128 c = inst->signed_value();
  uint32_t shift = 128 - bitsize;
  __int128 t = (c << shift) >> shift;
  return c == t;
}

bool is_boolean_sext(Inst *inst)
{
  return inst->op == Op::SEXT && inst->args[0]->bitsize == 1;
}

bool is_boolean_zext(Inst *inst)
{
  return inst->op == Op::ZEXT && inst->args[0]->bitsize == 1;
}

void flatten_concat(Inst *inst, std::vector<Inst *>& elems)
{
  Op op = inst->op;
  if (inst->args[1]->op == op)
    flatten_concat(inst->args[1], elems);
  else
    elems.push_back(inst->args[1]);
  if (inst->args[0]->op == op)
    flatten_concat(inst->args[0], elems);
  else
    elems.push_back(inst->args[0]);
}

Inst *cfold_ashr(Inst *inst)
{
  __int128 arg1_val = inst->args[0]->signed_value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  if (arg2_val > 127)
    arg2_val = 127;
  return inst->bb->value_inst(arg1_val >> arg2_val, inst->bitsize);
}

Inst *cfold_lshr(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  if (arg2_val > 127)
    return inst->bb->value_inst(0, inst->bitsize);
  return inst->bb->value_inst(arg1_val >> arg2_val, inst->bitsize);
}

Inst *cfold_shl(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  if (arg2_val > 127)
    return inst->bb->value_inst(0, inst->bitsize);
  return inst->bb->value_inst(arg1_val << arg2_val, inst->bitsize);
}

Inst *cfold_add(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val + arg2_val, inst->bitsize);
}

Inst *cfold_sub(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val - arg2_val, inst->bitsize);
}

Inst *cfold_and(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val & arg2_val, inst->bitsize);
}

Inst *cfold_or(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val | arg2_val, inst->bitsize);
}

Inst *cfold_xor(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val ^ arg2_val, inst->bitsize);
}

Inst *cfold_concat(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  unsigned __int128 val = (arg1_val << inst->args[1]->bitsize) | arg2_val;
  return inst->bb->value_inst(val, inst->bitsize);
}

Inst *cfold_mul(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val * arg2_val, inst->bitsize);
}

Inst *cfold_extract(Inst *inst)
{
  unsigned __int128 arg_val = inst->args[0]->value();
  arg_val >>= inst->args[2]->value();
  return inst->bb->value_inst(arg_val, inst->bitsize);
}

Inst *cfold_neg(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  return inst->bb->value_inst(-arg1_val, inst->bitsize);
}

Inst *cfold_not(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  return inst->bb->value_inst(~arg1_val, inst->bitsize);
}

Inst *cfold_ne(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val != arg2_val, 1);
}

Inst *cfold_eq(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val == arg2_val, 1);
}

Inst *cfold_ule(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val <= arg2_val, 1);
}

Inst *cfold_ult(Inst *inst)
{
  unsigned __int128 arg1_val = inst->args[0]->value();
  unsigned __int128 arg2_val = inst->args[1]->value();
  return inst->bb->value_inst(arg1_val < arg2_val, 1);
}

Inst *cfold_sle(Inst *inst)
{
  uint32_t shift = 128 - inst->args[0]->bitsize;
  __int128 arg1_val = inst->args[0]->value();
  arg1_val = (arg1_val << shift) >> shift;
  __int128 arg2_val = inst->args[1]->value();
  arg2_val = (arg2_val << shift) >> shift;
  return inst->bb->value_inst(arg1_val <= arg2_val, 1);
}

Inst *cfold_slt(Inst *inst)
{
  uint32_t shift = 128 - inst->args[0]->bitsize;
  __int128 arg1_val = inst->args[0]->value();
  arg1_val = (arg1_val << shift) >> shift;
  __int128 arg2_val = inst->args[1]->value();
  arg2_val = (arg2_val << shift) >> shift;
  return inst->bb->value_inst(arg1_val < arg2_val, 1);
}

Inst *cfold_zext(Inst *inst)
{
  unsigned __int128 arg_val = inst->args[0]->value();
  return inst->bb->value_inst(arg_val, inst->bitsize);
}

Inst *cfold_sext(Inst *inst)
{
  __int128 arg_val = inst->args[0]->value();
  uint32_t shift = 128 - inst->args[0]->bitsize;
  arg_val <<= shift;
  arg_val >>= shift;
  return inst->bb->value_inst(arg_val, inst->bitsize);
}

Inst *simplify_mem_size(Inst *inst, const std::map<uint64_t,uint64_t>& id2size)
{
  if (inst->args[0]->op == Op::VALUE)
    {
      uint64_t id = inst->args[0]->value();
      auto it = id2size.find(id);
      if (it != id2size.end())
	return inst->bb->value_inst(it->second, inst->bitsize);
    }
  return inst;
}

std::pair<Inst *, unsigned __int128> get_mult(Inst *inst)
{
  if (inst->op == Op::MUL && inst->args[1]->op == Op::VALUE)
    return {inst->args[0], inst->args[1]->value()};

  return {inst, 1};
}

Inst *Simplify::simplify_add()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // add x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // add (neg x), (neg y) -> neg (add x, y)
  // add x, (neg y) -> sub x, y
  // add (neg x), y -> sub y, x
  if (arg1->op == Op::NEG && arg2->op == Op::NEG)
    {
      Inst *add = build_inst(Op::ADD, arg1->args[0], arg2->args[0]);
      return build_inst(Op::NEG, add);
    }
  if (arg2->op == Op::NEG)
    return build_inst(Op::SUB, arg1, arg2->args[0]);
  if (arg1->op == Op::NEG)
    return build_inst(Op::SUB, arg2, arg1->args[0]);

  // add (add, x, c2), c1 -> add x, (c1 + c2)
  if (arg2->op == Op::VALUE &&
      arg1->op == Op::ADD &&
      arg1->args[1]->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg2->value();
      unsigned __int128 c2 = arg1->args[1]->value();
      Inst *val = value_inst(c1 + c2, inst->bitsize);
      return build_inst(Op::ADD, arg1->args[0], val);
    }

  // add (add, x, c1), (add, y, c2) -> add (add x, y), (c1 + c2)
  if (arg1->op == Op::ADD
      && arg1->args[1]->op == Op::VALUE
      && arg2->op == Op::ADD
      && arg2->args[1]->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg1->args[1]->value();
      unsigned __int128 c2 = arg2->args[1]->value();
      Inst *add = build_inst(Op::ADD, arg1->args[0], arg2->args[0]);
      return build_inst(Op::ADD, add, value_inst(c1 + c2, add->bitsize));
    }

  // add (add, x, c), y -> add (add x, y), c
  // add y, (add, x, c) -> add (add x, y), c
  if (arg1->op == Op::ADD && arg1->args[1]->op == Op::VALUE)
    {
      Inst *add = build_inst(Op::ADD, arg1->args[0], arg2);
      return build_inst(Op::ADD, add, arg1->args[1]);
    }
  if (arg2->op == Op::ADD && arg2->args[1]->op == Op::VALUE)
    {
      Inst *add = build_inst(Op::ADD, arg2->args[0], arg1);
      return build_inst(Op::ADD, add, arg2->args[1]);
    }

  // add (mul x, c1), (mul x, c2) -> mul x, (c1 + c2)
  // The "multiplication" may be just x, which is then treated as x * 1.
  {
    auto [x1, c1] = get_mult(arg1);
    auto [x2, c2] = get_mult(arg2);
    if (x1 == x2)
      return build_inst(Op::MUL, x1, value_inst(c1 + c2, inst->bitsize));
  }

  // For Boolean x, y: add x, y -> not (eq x, y)
  if (inst->bitsize == 1)
    return build_inst(Op::NOT, build_inst(Op::EQ, arg1, arg2));

  // add x, (not y) -> add (sub x, y), -1
  // add (not x), y -> add (sub y, x), -1
  if (inst->bitsize <= 128 && arg2->op == Op::NOT)
    {
      Inst *new_inst = build_inst(Op::SUB, arg1, arg2->args[0]);
      Inst *m1 = value_inst(-1, inst->bitsize);
      return build_inst(Op::ADD, new_inst, m1);
    }
  if (inst->bitsize <= 128 && arg1->op == Op::NOT)
    {
      Inst *new_inst = build_inst(Op::SUB, arg2, arg1->args[0]);
      Inst *m1 = value_inst(-1, inst->bitsize);
      return build_inst(Op::ADD, new_inst, m1);
    }

  return inst;
}

Inst *Simplify::simplify_and()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // and x, 0 -> 0
  if (is_value_zero(arg2))
    return arg2;

  // For Boolean constant 0:
  //  * and x, (zext 0) -> 0
  //  * and (zext 0), x -> 0
  if (is_boolean_zext(arg1) && is_value_zero(arg1->args[0]))
    return arg1;
  if (is_boolean_zext(arg2) && is_value_zero(arg2->args[0]))
    return arg2;

  // and x, -1 -> x
  if (is_value_m1(arg2))
    return arg1;

  // For Boolean constant 1:
  //  * and x, (sext 1) -> x
  //  * and (sext 1), x -> x
  if (is_boolean_sext(arg1) && is_value_m1(arg1->args[0]))
    return arg2;
  if (is_boolean_sext(arg2) && is_value_m1(arg2->args[0]))
    return arg1;

  // and x, x -> x
  if (arg1 == arg2)
    return arg1;

  // and (and, x, c2), c1 -> and x, (c1 & c2)
  if (arg2->op == Op::VALUE &&
      arg1->op == Op::AND &&
      arg1->args[1]->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg2->value();
      unsigned __int128 c2 = arg1->args[1]->value();
      Inst *val = value_inst(c1 & c2, inst->bitsize);
      return build_inst(Op::AND, arg1->args[0], val);
    }

  // and (sext x) (sext y) -> sext (and x, y)
  // and (zext x) (zext y) -> zext (and x, y)
  if (((arg1->op == Op::SEXT && arg2->op == Op::SEXT)
       || (arg1->op == Op::ZEXT && arg2->op == Op::ZEXT))
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    {
      Inst *new_inst = build_inst(Op::AND, arg1->args[0], arg2->args[0]);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // and (sext x), c -> sext (and x, (trunc c))
  // and (zext x), c -> zext (and x, (trunc c))
  if ((arg1->op == Op::SEXT
       && arg2->op == Op::VALUE
       && is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
      || (arg1->op == Op::ZEXT && arg2->op == Op::VALUE))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      Inst *new_inst = build_inst(Op::AND, arg1->args[0], new_const);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // and (not x), x -> 0
  // and x, (not x) -> 0
  if (arg1->op == Op::NOT && arg1->args[0] == arg2)
    return value_inst(0, inst->bitsize);
  if (arg2->op == Op::NOT && arg2->args[0] == arg1)
    return value_inst(0, inst->bitsize);

  // For Boolean x: and (sext x), 1 -> zext x
  if (is_boolean_sext(arg1) && is_value_one(arg2))
    return build_inst(Op::ZEXT, arg1->args[0], arg1->args[1]);

  // and (memory x, y, z), (-1 << c) -> memory x, y, z if c is <=
  // ptr_offset_bits.
  if (arg1->op == Op::MEMORY
      && arg2->op == Op::VALUE
      && popcount(arg2->value()) + ctz(arg2->value()) == inst->bitsize
      && ctz(arg2->value()) <= inst->bb->func->module->ptr_offset_bits)
    return arg1;

  // and x, (-1 >> c) -> zext (trunc x)
  if (arg2->op == Op::VALUE
      && popcount(arg2->value()) + clz(arg2->value()) == 128)
    {
      Inst *trunc_x =
	build_inst(Op::EXTRACT, arg1, popcount(arg2->value()) - 1, 0);
      return build_inst(Op::ZEXT, trunc_x, arg1->bitsize);
    }

  // and (ite x, y, z), x -> and x, y
  // and x, (ite x, y, z) -> and x, y
  // and (ite x, y, z), (not x) -> and (not x), z
  // and (not x), (ite x, y, z) -> and (not x), z
  if (arg1->op == Op::ITE && arg1->args[0] == arg2)
    return build_inst(Op::AND, arg1->args[1], arg2);
  if (arg2->op == Op::ITE && arg2->args[0] == arg1)
    return build_inst(Op::AND, arg2->args[1], arg1);
  if (arg1->op == Op::ITE
      && arg2->op == Op::NOT
      && arg1->op == Op::ITE && arg1->args[0] == arg2->args[0])
    return build_inst(Op::AND, arg1->args[2], arg2);
  if (arg2->op == Op::ITE
      && arg1->op == Op::NOT
      && arg2->op == Op::ITE && arg2->args[0] == arg1->args[0])
    return build_inst(Op::AND, arg2->args[2], arg1);

  return inst;
}

Inst *Simplify::simplify_concat()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // concat (concat x, c2), c1 -> concat x, c
  if (arg2->op == Op::VALUE
      && arg1->op == Op::CONCAT
      && arg1->args[1]->op == Op::VALUE
      && arg2->bitsize + arg1->args[1]->bitsize <= 128)
    {
      Inst *new_const = build_inst(Op::CONCAT, arg1->args[1], arg2);
      return build_inst(Op::CONCAT, arg1->args[0], new_const);
    }

  // We canonicalize concat so sequences of concat are always expressed
  // as "concat x, (concat y, concat ...)". The intention is that we should
  // get the same IR if we load an 8-byte value as if we concatenate two
  // 4-byte values.
  if (arg1->op == Op::CONCAT)
    {
      std::vector<Inst *> elems;
      flatten_concat(arg1, elems);
      Inst *new_inst = arg2;
      for (auto elem : elems)
	{
	  new_inst = build_inst(Op::CONCAT, elem, new_inst);
	}
      return new_inst;
    }

  // concat 0, x -> zext x
  if (is_value_zero(arg1))
    return build_inst(Op::ZEXT, arg2, inst->bitsize);

  // concat c1, (concat c2, x)) -> concat c, x
  if (arg1->op == Op::VALUE
      && arg2->op == Op::CONCAT
      && arg2->args[0]->op == Op::VALUE
      && arg1->bitsize + arg2->args[0]->bitsize <= 128)
    {
      Inst *new_const = build_inst(Op::CONCAT, arg1, arg2->args[0]);
      return build_inst(Op::CONCAT, new_const, arg2->args[1]);
    }

  // concat (sext x), y -> sext (concat x, y)
  // concat (zext x), y -> zext (concat x, y)
  if (arg1->op == Op::SEXT || arg1->op == Op::ZEXT)
    {
      Inst *concat = build_inst(Op::CONCAT, arg1->args[0], arg2);
      return build_inst(arg1->op, concat, inst->bitsize);
    }

  // concat (extract x, hi1, lo1), (extract x, hi2, lo2)
  //   -> extract x, hi1, lo2) if lo1 = hi2 + 1
  if (arg1->op == Op::EXTRACT
      && arg2->op == Op::EXTRACT
      && arg1->args[0] == arg2->args[0]
      && arg1->args[2]->value() == arg2->args[1]->value() + 1)
    {
      Inst *x = arg1->args[0];
      Inst *hi1 = arg1->args[1];
      Inst *lo2 = arg2->args[2];
      return build_inst(Op::EXTRACT, x, hi1, lo2);
    }

  // concat (extract x, hi1, lo1), (concat (extract x, hi2, lo2), y)
  //   -> (concat (extract x, hi1, lo2)), y) if lo1 = hi2 + 1
  if (arg1->op == Op::EXTRACT
      && arg2->op == Op::CONCAT
      && arg2->args[0]->op == Op::EXTRACT
      && arg1->args[0] == arg2->args[0]->args[0]
      && (arg1->args[2]->value()
	  == arg2->args[0]->args[1]->value() + 1))
    {
      Inst *x = arg1->args[0];
      Inst *y = arg2->args[1];
      Inst *hi1 = arg1->args[1];
      Inst *lo2 = arg2->args[0]->args[2];
      Inst *new_inst = build_inst(Op::EXTRACT, x, hi1, lo2);
      return build_inst(Op::CONCAT, new_inst, y);
    }

  // For Boolean x: concat x, x -> sext x
  if (arg1->bitsize == 1 && arg1 == arg2)
    return build_inst(Op::SEXT, arg1, inst->bitsize);

  // For Boolean x: concat x, (sext x) -> sext x
  if (is_boolean_sext(arg2) && arg1 == arg2->args[0])
    return build_inst(Op::SEXT, arg1, inst->bitsize);

  // For Boolean x: concat x, (concat x, y) -> sext (concat x, y)
  if (arg1->bitsize == 1
      && arg2->op == Op::CONCAT
      && arg2->args[0] == arg1)
    return build_inst(Op::SEXT, arg2, inst->bitsize);

  // For Boolean x: concat x, (sext (concat x, y)) -> sext (concat x, y)
  if (arg1->bitsize == 1
      && arg2->op == Op::SEXT
      && arg2->args[0]->op == Op::CONCAT
      && arg2->args[0]->args[0] == arg1)
    return build_inst(Op::SEXT, arg2->args[0], inst->bitsize);

  // concat (extract x, x->bitsize-1, x->bitsize-1), x -> sext x
  if (arg1->op == Op::EXTRACT
      && arg1->args[0] == arg2
      && arg1->args[1] == arg1->args[2]
      && arg1->args[1]->value() == arg2->bitsize - 1)
    return build_inst(Op::SEXT, arg2, inst->bitsize);

  // concat (extract x, x->bitsize-1, x->bitsize-1), (sext x) -> sext x
  if (arg2->op == Op::SEXT
      && arg1->op == Op::EXTRACT
      && arg1->args[0] == arg2->args[0]
      && arg1->args[1] == arg1->args[2]
      && arg1->args[1]->value() == arg2->args[0]->bitsize - 1)
    return build_inst(Op::SEXT, arg2->args[0], inst->bitsize);

  // concat (extract x, x->bitsize-1, x->bitsize-1), concat (x, y)
  //   -> sext (concat x, y)
  if (arg2->op == Op::CONCAT
      && arg1->op == Op::EXTRACT
      && arg1->args[0] == arg2->args[0]
      && arg1->args[1] == arg1->args[2]
      && arg1->args[1]->value() == arg2->args[0]->bitsize - 1)
    return build_inst(Op::SEXT, arg2,  inst->bitsize);

  // concat (extract x, x->bitsize-1, x->bitsize-1), sext (concat (x, y))
  //   -> sext (concat x, y)
  if (arg2->op == Op::SEXT
      && arg2->args[0]->op == Op::CONCAT
      && arg1->op == Op::EXTRACT
      && arg1->args[0] == arg2->args[0]->args[0]
      && arg1->args[1] == arg1->args[2]
      && arg1->args[1]->value() == arg2->args[0]->args[0]->bitsize - 1)
    return build_inst(Op::SEXT, arg2->args[0],  inst->bitsize);

  return inst;
}

Inst *Simplify::simplify_eq()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // For Boolean x: x == 1 -> x
  if (arg1->bitsize == 1 && is_value_one(arg2))
    return arg1;

  // For Boolean x: x == 0 -> not x
  if (arg1->bitsize == 1 && is_value_zero(arg2))
    return build_inst(Op::NOT, arg1);

  // x == x -> true
  if (arg1 == arg2)
    return value_inst(1, 1);

  // (x - y) == 0 -> x == y
  if (arg1->op == Op::SUB && is_value_zero(arg2))
    return build_inst(Op::EQ, arg1->args[0], arg1->args[1]);

  // (zext x) == (zext y) -> x == y
  // (sext x) == (sext y) -> x == y
  if ((arg1->op == Op::ZEXT || arg1->op == Op::SEXT)
      && arg1->op == arg2->op
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    return build_inst(Op::EQ, arg1->args[0], arg2->args[0]);

  // (zext x) == c -> x == c if (zext (trunc c)) == c
  // (sext x) == c -> x == c if (sext (trunc c)) == c
  if (arg1->op == Op::ZEXT
      && is_nbit_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      return build_inst(Op::EQ, arg1->args[0], new_const);
    }
  if (arg1->op == Op::SEXT
      && is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      return build_inst(Op::EQ, arg1->args[0], new_const);
    }

  // (zext x) == c -> 0 if (zext (trunc c)) != c
  // (sext x) == c -> 0 if (sext (trunc c)) != c
  if (arg1->op == Op::ZEXT
      && arg2->op == Op::VALUE
      && !is_nbit_value(arg2, arg1->args[0]->bitsize))
    return value_inst(0, 1);
  if (arg1->op == Op::SEXT
      && arg2->op == Op::VALUE
      && !is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
    return value_inst(0, 1);

  // For Boolean x: eq (concat x, y), 0 -> (and (not x), (eq y, 0))
  if (arg1->op == Op::CONCAT
      && arg1->args[0]->bitsize == 1
      && is_value_zero(arg2))
    {
      Inst *not_x = build_inst(Op::NOT, arg1->args[0]);
      Inst *zero = value_inst(0, arg1->args[1]->bitsize);
      Inst *eq = build_inst(Op::EQ, arg1->args[1], zero);
      return build_inst(Op::AND, not_x, eq);
    }

  // (not x) == (not y) -> x == y
  if (arg1->op == Op::NOT && arg2->op == Op::NOT)
    return build_inst(Op::EQ, arg1->args[0], arg2->args[0]);

  // (neg x) == (neg y) -> x == y
  if (arg1->op == Op::NEG && arg2->op == Op::NEG)
    return build_inst(Op::EQ, arg1->args[0], arg2->args[0]);

  // eq (neg x), c -> eq x, -c
  if (arg1->op == Op::NEG && arg2->op == Op::VALUE)
    {
      unsigned __int128 c = arg2->value();
      return build_inst(Op::EQ, arg1->args[0], value_inst(-c, arg2->bitsize));
    }

  // eq (add x, c1), c2 -> eq x, (c2 - c1)
  if (arg1->op == Op::ADD
      && arg1->args[1]->op == Op::VALUE
      && arg2->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg1->args[1]->value();
      unsigned __int128 c2 = arg2->value();
      Inst *new_const = value_inst(c2 - c1, arg1->bitsize);
      return build_inst(Op::EQ, arg1->args[0], new_const);
    }

  // eq (sub c1, x), c2 -> eq x, (c1 - c2)
  if (arg1->op == Op::SUB
      && arg1->args[0]->op == Op::VALUE
      && arg2->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg1->args[0]->value();
      unsigned __int128 c2 = arg2->value();
      Inst *new_const = value_inst(c1 - c2, arg1->bitsize);
      return build_inst(Op::EQ, arg1->args[1], new_const);
    }

  // eq (add x, y), (add x, z) -> eq y, z
  // eq (add x, y), (add z, x) -> eq y, z
  // eq (add y, x), (add x, z) -> eq y, z
  // eq (add y, x), (add z, x) -> eq y, z
  if (arg1->op == Op::ADD && arg2->op == Op::ADD)
    {
      if (arg1->args[0] == arg2->args[0])
	return build_inst(Op::EQ, arg1->args[1], arg2->args[1]);
      if (arg1->args[0] == arg2->args[1])
	return build_inst(Op::EQ, arg1->args[1], arg2->args[0]);
      if (arg1->args[1] == arg2->args[0])
	return build_inst(Op::EQ, arg1->args[0], arg2->args[1]);
      if (arg1->args[1] == arg2->args[1])
	return build_inst(Op::EQ, arg1->args[0], arg2->args[0]);
    }

  // eq (sub x, y), (sub x, z) -> eq y, z
  // eq (sub y, x), (sub z, x) -> eq y, z
  if (arg1->op == Op::SUB && arg2->op == Op::SUB)
    {
      if (arg1->args[0] == arg2->args[0])
	return build_inst(Op::EQ, arg1->args[1], arg2->args[1]);
      if (arg1->args[1] == arg2->args[1])
	return build_inst(Op::EQ, arg1->args[0], arg2->args[0]);
    }

  // eq (xor x, y), 0 -> eq x, y
  if (arg1->op == Op::XOR && is_value_zero(arg2))
    return build_inst(Op::EQ, arg1->args[0], arg1->args[1]);

  // eq (ite (ult x, c), x, c), x -> ult x, c+1
  // eq x, (ite (ult x, c), x, c) -> ult x, c+1
  if (arg1->op == Op::ITE
      && arg1->args[0]->op == Op::ULT
      && arg1->args[0]->args[0] == arg2
      && arg1->args[0]->args[0] == arg1->args[1]
      && arg1->args[0]->args[1] == arg1->args[2]
      && arg1->args[0]->args[1]->op == Op::VALUE
      && !is_value_m1(arg1->args[0]->args[1]))
    {
      Inst *c = arg1->args[0]->args[1];
      Inst *new_c = value_inst(c->value() + 1, arg1->bitsize);
      return build_inst(Op::ULT, arg2, new_c);
    }
  if (arg2->op == Op::ITE
      && arg2->args[0]->op == Op::ULT
      && arg2->args[0]->args[0] == arg1
      && arg2->args[0]->args[0] == arg2->args[1]
      && arg2->args[0]->args[1] == arg2->args[2]
      && arg2->args[0]->args[1]->op == Op::VALUE
      && !is_value_m1(arg2->args[0]->args[1]))
    {
      Inst *c = arg2->args[0]->args[1];
      Inst *new_c = value_inst(c->value() + 1, arg2->bitsize);
      return build_inst(Op::ULT, arg1, new_c);
    }

  // eq x, (ite (ult y, x), y, x) -> not (ult y, x)
  // eq x, (ite (slt y, x), y, x) -> not (slt y, x)
  // eq (ite (ult y, x), y, x), x -> not (ult y, x)
  // eq (ite (slt y, x), y, x), x -> not (slt y, x)
  // eq x, (ite (ult x, y), y, x) -> not (ult x, y)
  // eq x, (ite (slt x, y), y, x) -> not (slt x, y)
  // eq (ite (ult x, y), y, x), x -> not (ult x, y)
  // eq (ite (slt x, y), y, x), x -> not (slt x, y)
  if (arg2->op == Op::ITE)
    {
      Inst *const ite_arg1 = arg2->args[0];
      Inst *const ite_arg2 = arg2->args[1];
      Inst *const ite_arg3 = arg2->args[2];
      if ((ite_arg1->op == Op::ULT || ite_arg1->op == Op::SLT)
	  && ite_arg1->args[0] == ite_arg2
	  && ite_arg1->args[1] == ite_arg3
	  && ite_arg3 == arg1)
	return build_inst(Op::NOT, ite_arg1);
    }
  if (arg1->op == Op::ITE)
    {
      Inst *const ite_arg1 = arg1->args[0];
      Inst *const ite_arg2 = arg1->args[1];
      Inst *const ite_arg3 = arg1->args[2];
      if ((ite_arg1->op == Op::ULT || ite_arg1->op == Op::SLT)
	  && ite_arg1->args[0] == ite_arg2
	  && ite_arg1->args[1] == ite_arg3
	  && ite_arg3 == arg2)
	return build_inst(Op::NOT, ite_arg1);
    }
  if (arg2->op == Op::ITE)
    {
      Inst *const ite_arg1 = arg2->args[0];
      Inst *const ite_arg2 = arg2->args[1];
      Inst *const ite_arg3 = arg2->args[2];
      if ((ite_arg1->op == Op::ULT || ite_arg1->op == Op::SLT)
	  && ite_arg1->args[1] == ite_arg2
	  && ite_arg1->args[0] == ite_arg3
	  && ite_arg3 == arg1)
	return build_inst(Op::NOT, ite_arg1);
    }
  if (arg1->op == Op::ITE)
    {
      Inst *const ite_arg1 = arg1->args[0];
      Inst *const ite_arg2 = arg1->args[1];
      Inst *const ite_arg3 = arg1->args[2];
      if ((ite_arg1->op == Op::ULT || ite_arg1->op == Op::SLT)
	  && ite_arg1->args[1] == ite_arg2
	  && ite_arg1->args[0] == ite_arg3
	  && ite_arg3 == arg2)
	return build_inst(Op::NOT, ite_arg1);
    }

  return inst;
}

Inst *Simplify::simplify_ne()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // ne x, y -> not (eq x, y)
  return build_inst(Op::NOT, build_inst(Op::EQ, arg1, arg2));
}

Inst *Simplify::simplify_ashr()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // ashr x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // ashr x, c -> sext (extract x (bitsize-1) (bitsize-1)) if c >= (bitsize-1)
  if (arg2->op == Op::VALUE && arg2->value() >= (inst->bitsize - 1))
    {
      Inst *idx = value_inst(inst->bitsize - 1, 32);
      Inst *new_inst = build_inst(Op::EXTRACT, arg1, idx, idx);
      return build_inst(Op::SEXT, new_inst, inst->bitsize);
    }

  // ashr x, c -> sext (extract x)
  if (arg2->op == Op::VALUE)
    {
      Inst *new_inst =
	build_inst(Op::EXTRACT, arg1, inst->bitsize - 1, arg2->value());
      return build_inst(Op::SEXT, new_inst, inst->bitsize);
    }

  return inst;
}

Inst *Simplify::simplify_lshr()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // lshr x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // lshr x, c -> 0 if c >= bitsize
  if (arg2->op == Op::VALUE && arg2->value() >= inst->bitsize)
    return value_inst(0, inst->bitsize);

  // lshr x, c -> zext (extract x)
  if (arg2->op == Op::VALUE)
    {
      Inst *new_inst =
	build_inst(Op::EXTRACT, arg1, inst->bitsize - 1, arg2->value());
      return build_inst(Op::ZEXT, new_inst, inst->bitsize);
    }

  return inst;
}

bool is_in_chain(Inst *inst, Op op, Inst *chain)
{
  Inst *arg1 = chain->args[0];
  Inst *arg2 = chain->args[1];

  if (inst == arg1)
    return true;
  if (inst == arg2)
    return true;
  if (arg1->op == op && is_in_chain(inst, op, arg1))
    return true;
  if (arg2->op == op && is_in_chain(inst, op, arg2))
    return true;

  return false;
}

Inst *Simplify::simplify_or()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // or x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // For Boolean constant 0:
  //  * or x, (zext 0) -> x
  //  * or (zext 0), x -> x
  if (is_boolean_zext(arg1) && is_value_zero(arg1->args[0]))
    return arg2;
  if (is_boolean_zext(arg2) && is_value_zero(arg2->args[0]))
    return arg1;

  // or x, -1 -> -1
  if (is_value_m1(arg2))
    return arg2;

  // For Boolean constant 1:
  //  * or x, (sext 1) -> x
  //  * or (sext 1), x -> x
  if (is_boolean_sext(arg1) && is_value_m1(arg1->args[0]))
    return arg1;
  if (is_boolean_sext(arg2) && is_value_m1(arg2->args[0]))
    return arg2;

  // or x, x -> x
  if (arg1 == arg2)
    return arg1;

  // or (sext x) (sext y) -> sext (or x, y)
  // or (zext x) (zext y) -> zext (or x, y)
  if (((arg1->op == Op::SEXT && arg2->op == Op::SEXT)
       || (arg1->op == Op::ZEXT && arg2->op == Op::ZEXT))
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    {
      Inst *new_inst = build_inst(Op::OR, arg1->args[0], arg2->args[0]);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // or (sext x), c -> sext (and x, (trunc c))
  // or (zext x), c -> zext (and x, (trunc c))
  if ((arg1->op == Op::SEXT
       && arg2->op == Op::VALUE
       && is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
      || (arg1->op == Op::ZEXT
	  && arg2->op == Op::VALUE
	  && is_nbit_value(arg2, arg1->args[0]->bitsize)))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      Inst *new_inst = build_inst(Op::OR, arg1->args[0], new_const);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // or (not x), x -> -1
  // or x, (not x) -> -1
  if (arg1->op == Op::NOT && arg1->args[0] == arg2)
    return value_inst(-1, inst->bitsize);
  if (arg2->op == Op::NOT && arg2->args[0] == arg1)
    return value_inst(-1, inst->bitsize);

  // For Boolean x: or (zext x), 1 -> 1
  if (arg1->op == Op::ZEXT
      && arg1->args[0]->bitsize == 1
      && is_value_one(arg2))
    return arg2;

  // or (slt x, y) (eq (x, y)) -> not (slt y, x)
  // or (ult x, y) (eq (x, y)) -> not (ult y, x)
  if (arg1->op == Op::EQ || arg2->op == Op::EQ)
    {
      Inst *a1 = arg1;
      Inst *a2 = arg2;
      if (a1->op == Op::EQ)
	std::swap(a1, a2);
      if ((a1->op == Op::SLT || a1->op == Op::ULT)
	  && ((a1->args[0] == a2->args[0] && (a1->args[1] == a2->args[1]))
	      || (a1->args[0] == a2->args[1] && (a1->args[1] == a2->args[0]))))
	{
	  Inst *new_inst = build_inst(a1->op, a1->args[1], a1->args[0]);
	  return build_inst(Op::NOT, new_inst);
	}
    }

  // or x, (and x, y) -> x
  if (arg1->op == Op::AND && is_in_chain(arg2, Op::AND, arg1))
    return arg2;
  if (arg2->op == Op::AND && is_in_chain(arg1, Op::AND, arg2))
    return arg1;

  return inst;
}

Inst *Simplify::simplify_xor()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // xor x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // xor x, -1 -> not x
  if (is_value_m1(arg2))
    return build_inst(Op::NOT, arg1);

  // xor x, x -> 0
  if (arg1 == arg2)
    return value_inst(0, inst->bitsize);

  // xor (sext x) (sext y) -> sext (xor x, y)
  // xor (zext x) (zext y) -> zext (xor x, y)
  if (((arg1->op == Op::SEXT && arg2->op == Op::SEXT)
       || (arg1->op == Op::ZEXT && arg2->op == Op::ZEXT))
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    {
      Inst *new_inst = build_inst(Op::XOR, arg1->args[0], arg2->args[0]);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // xor (sext x), c -> sext (and x, (trunc c))
  // xor (zext x), c -> zext (and x, (trunc c))
  if ((arg1->op == Op::SEXT
       && arg2->op == Op::VALUE
       && is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
      || (arg1->op == Op::ZEXT
	  && arg2->op == Op::VALUE
	  && is_nbit_value(arg2, arg1->args[0]->bitsize)))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      Inst *new_inst = build_inst(Op::XOR, arg1->args[0], new_const);
      return build_inst(arg1->op, new_inst, arg1->args[1]);
    }

  // For Boolean x: xor (zext x), 1 -> zext (not x)
  if (arg1->op == Op::ZEXT
      && arg1->args[0]->bitsize == 1
      && is_value_one(arg2))
    {
      Inst *new_inst = build_inst(Op::NOT, arg1->args[0]);
      return build_inst(Op::ZEXT, new_inst, arg1->args[1]);
    }

  // xor (xor x, y), x -> y
  if (arg1->op == Op::XOR && arg1->args[0] == arg2)
    return arg1->args[1];
  if (arg1->op == Op::XOR && arg1->args[1] == arg2)
    return arg1->args[0];
  if (arg2->op == Op::XOR && arg2->args[0] == arg1)
    return arg2->args[1];
  if (arg2->op == Op::XOR && arg2->args[1] == arg1)
    return arg2->args[0];

  // For Boolean x, y: xor x, y -> not (eq x, y)
  if (inst->bitsize == 1)
    return build_inst(Op::NOT, build_inst(Op::EQ, arg1, arg2));

  return inst;
}

Inst *Simplify::simplify_s2f()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // s2f (sext x) -> s2f x
  if (arg1->op == Op::SEXT)
    return build_inst(Op::S2F, arg1->args[0], arg2);

  return inst;
}

Inst *Simplify::simplify_u2f()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // u2f (zext x) -> u2f x
  if (arg1->op == Op::ZEXT)
    return build_inst(Op::U2F, arg1->args[0], arg2);

  return inst;
}

Inst *Simplify::simplify_sext()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // Canonicalize "sext -1" as sext of a 1-bit constant 1.
  if (is_value_m1(arg1) && arg1->bitsize > 1)
    return build_inst(Op::SEXT, value_inst(1, 1), arg2);

  // sext (sext x) -> sext x
  if (arg1->op == Op::SEXT)
    return build_inst(Op::SEXT, arg1->args[0], arg2);

  // sext (zext x) -> zext x
  if (arg1->op == Op::ZEXT)
    return build_inst(Op::ZEXT, arg1->args[0], arg2);

  // sext (slt x, 0) -> sext (extract x, x->bitsize-1, x->bitsize-1)
  if (arg1->op == Op::SLT && is_value_zero(arg1->args[1]))
    {
      Inst *x = arg1->args[0];
      Inst *bit = build_inst(Op::EXTRACT, x, x->bitsize - 1, x->bitsize - 1);
      return build_inst(Op::SEXT, bit, inst->bitsize);
    }

  return inst;
}

Inst *Simplify::simplify_zext()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // Canonicalize "zext 0" as zext of a 1-bit constant 0.
  if (is_value_zero(arg1) && arg1->bitsize > 1)
    return build_inst(Op::ZEXT, value_inst(0, 1), arg2);

  // zext (zext x) -> zext x
  if (arg1->op == Op::ZEXT)
    return build_inst(Op::ZEXT, arg1->args[0], arg2);

  // zext (concat c, x) -> concat c', x
  if (arg1->op == Op::CONCAT
      && arg1->args[0]->op == Op::VALUE
      && arg1->args[0]->bitsize < 128)
    {
      Inst *c = arg1->args[0];
      uint32_t ext_bitsize = inst->bitsize - arg1->bitsize;
      uint32_t const_bitsize = c->bitsize + ext_bitsize;
      if (const_bitsize > 128)
	const_bitsize = 128;
      Inst *new_c = value_inst(c->value(), const_bitsize);
      Inst *res = build_inst(Op::CONCAT, new_c, arg1->args[1]);
      if (res->bitsize < inst->bitsize)
	res = build_inst(Op::ZEXT, res, inst->bitsize);
      return res;
    }

  return inst;
}

Inst *Simplify::simplify_mov()
{
  return inst->args[0];
}

Inst *Simplify::simplify_mul()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // mul x, 0 -> 0
  if (is_value_zero(arg2))
    return arg2;

  // mul x, 1 -> x
  if (is_value_one(arg2))
    return arg1;

  // mul (add x, c2), c1 -> add (mul x, c1), (c1 * c2)
  if (arg2->op == Op::VALUE &&
      arg1->op == Op::ADD &&
      arg1->args[1]->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg2->value();
      unsigned __int128 c2 = arg1->args[1]->value();
      Inst *new_inst = build_inst(Op::MUL, arg1->args[0], arg2);
      Inst *val = value_inst(c1 * c2, inst->bitsize);
      return build_inst(Op::ADD, new_inst, val);
    }

  // mul (mul x, c2), c1 -> mul x, (c1 * c2)
  if (arg2->op == Op::VALUE
      && arg1->op == Op::MUL
      && arg1->args[1]->op == Op::VALUE)
    {
      unsigned __int128 c1 = arg2->value();
      unsigned __int128 c2 = arg1->args[1]->value();
      Inst *c = value_inst(c1 * c2, inst->bitsize);
      return build_inst(Op::MUL, arg1->args[0], c);
    }

  // mul (zext (extract x, high, c)), (1 << c) -> zext (and x, ~((1 << c) - 1))
  if (is_value_pow2(arg2)
      && arg1->op == Op::ZEXT
      && arg1->args[0]->op == Op::EXTRACT
      && arg1->args[0]->args[2]->value() == ctz(arg2->value()))
    {
      Inst *x = arg1->args[0]->args[0];
      if (arg1->args[0]->args[1]->value() != x->bitsize - 1)
	x = build_inst(Op::EXTRACT, x, arg1->args[0]->args[1]->value(), 0);
      int shift_amount = arg1->args[0]->args[2]->value();
      Inst *mask = value_inst(((__int128)-1) << shift_amount, x->bitsize);
      Inst *res = build_inst(Op::AND, x, mask);
      if (res->bitsize < inst->bitsize)
	res = build_inst(Op::ZEXT, res, inst->bitsize);
      return res;
    }

  // mul (sext x), c -> mul (zext x), c if c = c1 << c2 and the sign extension
  // extends the value with <= c2 bits.
  if (arg1->op == Op::SEXT && arg2->op == Op::VALUE)
    {
      uint64_t c2 = ctz(arg2->value());
      if (arg1->bitsize - arg1->args[0]->bitsize <= c2)
	{
	  Inst *new_inst = build_inst(Op::ZEXT, arg1->args[0], arg1->args[1]);
	  return build_inst(Op::MUL, new_inst, arg2);
	}
    }

  return inst;
}

Inst *Simplify::simplify_neg()
{
  Inst *const arg1 = inst->args[0];

  // neg (neg x) -> x
  if (arg1->op == Op::NEG)
    return arg1->args[0];

  // For Boolean x: neg (zext x) -> sext x
  if (arg1->op == Op::ZEXT && arg1->args[0]->bitsize == 1)
    return build_inst(Op::SEXT, arg1->args[0], arg1->args[1]);

  // For Boolean x: neg (sext x) -> zext x
  if (arg1->op == Op::SEXT && arg1->args[0]->bitsize == 1)
    return build_inst(Op::ZEXT, arg1->args[0], arg1->args[1]);

  return inst;
}

Inst *Simplify::simplify_not()
{
  Inst *const arg1 = inst->args[0];

  // not (not x) -> x
  if (arg1->op == Op::NOT)
    return arg1->args[0];

  // For Boolean x: not (sext x) -> sext (not x)
  if (is_boolean_sext(arg1))
    {
      Inst *new_inst = build_inst(Op::NOT, arg1->args[0]);
      return build_inst(Op::SEXT, new_inst, arg1->args[1]);
    }

  // For Boolean constant 0: not (zext 0) -> sext 1
  if (is_boolean_zext(arg1) && is_value_zero(arg1->args[0]))
    return build_inst(Op::SEXT, value_inst(1, 1), arg1->args[1]);

  return inst;
}

// Helper function for simplify_sadd_overflow and simplify_ssub_overflow.
// Check if inst is an instruction that extends more than one bit, or a
// VALUE where the two most significant bits are `00` or `11`.
bool is_ext(Inst *inst)
{
  Inst *const arg1 = inst->args[0];

  if (inst->op == Op::SEXT && arg1->bitsize < inst->bitsize - 1)
    return true;

  if (inst->op == Op::CONCAT
      && is_value_zero(arg1)
      && arg1->bitsize < inst->bitsize - 1)
    return true;

  if (inst->op == Op::VALUE && inst->bitsize >= 3)
    {
      unsigned __int128 top_bits = inst->value() >> (inst->bitsize - 2);
      if (top_bits == 0 || top_bits == 3)
	return true;
    }

  return false;
}

Inst *Simplify::simplify_feq()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // feq x, x -> not (is_nan x)
  if (arg1 == arg2)
    return build_inst(Op::NOT, build_inst(Op::IS_NAN, arg1));

  return inst;
}

Inst *Simplify::simplify_fne()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // fne x, x -> is_nan x
  if (arg1 == arg2)
    return build_inst(Op::IS_NAN, arg1);

  // fne x, y -> not (feq x, y)
  return build_inst(Op::NOT, build_inst(Op::FEQ, arg1, arg2));
}

Inst *Simplify::simplify_sle()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // sle x, y -> not (slt y, x)
  return build_inst(Op::NOT, build_inst(Op::SLT, arg2, arg1));
}

Inst *Simplify::simplify_slt()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // slt x, x -> false
  if (arg1 == arg2)
    return value_inst(0, 1);

  // slt x, signed_min_val -> false
  if (is_value_signed_min(arg2))
    return value_inst(0, 1);

  // slt x, signed_max_val -> ne x, signed_max_val
  if (is_value_signed_max(arg2))
    return build_inst(Op::NE, arg1, arg2);

  // slt signed_min_val, x -> ne x, signed_min_val
  if (is_value_signed_min(arg1))
    return build_inst(Op::NE, arg2, arg1);

  // slt signed_max_val, x -> false
  if (is_value_signed_max(arg1))
    return value_inst(0, 1);

  // slt (zext x), c -> false if c <= 0
  if (arg1->op == Op::ZEXT
      && arg2->op == Op::VALUE
      && arg2->signed_value() <= 0)
    return value_inst(0, 1);

  // slt c, (zext x) -> true if c < 0
  if (arg1->op == Op::VALUE
      && arg1->signed_value() < 0
      && arg2->op == Op::ZEXT)
    return value_inst(1, 1);

  // slt c, (zext x) -> false if c >= (zext -1)
  if (arg2->op == Op::ZEXT
      && arg1->op == Op::VALUE
      && arg1->signed_value() >= (((__int128)1 << arg2->args[0]->bitsize) - 1))
    return value_inst(0, 1);

  // slt (zext x), (zext y) -> ult x, y
  if (arg1->op == Op::ZEXT
      && arg2->op == Op::ZEXT
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    return build_inst(Op::ULT, arg1->args[0], arg2->args[0]);

  // slt (zext x), c -> ult x, c if (zext (trunc c)) == c
  if (arg1->op == Op::ZEXT
      && is_nbit_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_c = value_inst(arg2->value(), arg1->args[0]->bitsize);
      return build_inst(Op::ULT, arg1->args[0], new_c);
    }

  // slt c, (zext x) -> ult c, x if (zext (trunc c)) == c
  if (arg2->op == Op::ZEXT
      && is_nbit_value(arg1, arg2->args[0]->bitsize))
    {
      Inst *new_c = value_inst(arg1->value(), arg2->args[0]->bitsize);
      return build_inst(Op::ULT, new_c, arg2->args[0]);
    }

  // slt (sext x), (sext y) -> slt x, y
  if (arg1->op == Op::SEXT
      && arg2->op == Op::SEXT
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    return build_inst(Op::SLT, arg1->args[0], arg2->args[0]);

  // slt (sext x), c -> slt x, (trunc c) if (sext (trunc c)) == c
  if (arg1->op == Op::SEXT
      && arg2->op == Op::VALUE
      && is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      return build_inst(Op::SLT, arg1->args[0], new_const);
    }

  // slt c, (sext x) -> slt (trunc c), x if (sext (trunc c)) == c
  if (arg1->op == Op::VALUE
      && arg2->op == Op::SEXT
      && is_nbit_signed_value(arg1, arg2->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg1->value(), arg2->args[0]->bitsize);
      return build_inst(Op::SLT, new_const, arg2->args[0]);
    }

  // slt (sext x), c -> true if (sext (trunc c)) != c && c > 0
  if (arg1->op == Op::SEXT
      && arg2->op == Op::VALUE
      && arg2->signed_value() > 0
      && !is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
    return value_inst(1, 1);

  // slt (sext x), c -> false if (sext (trunc c)) != c && c < 0
  if (arg1->op == Op::SEXT
      && arg2->op == Op::VALUE
      && arg2->signed_value() < 0
      && !is_nbit_signed_value(arg2, arg1->args[0]->bitsize))
    return value_inst(0, 1);

  // slt c, (sext x) -> false if (zext (trunc c)) != c && c > 0
  if (arg1->op == Op::VALUE
      && arg1->signed_value() > 0
      && arg2->op == Op::SEXT
      && !is_nbit_signed_value(arg1, arg2->args[0]->bitsize))
    return value_inst(0, 1);

  // slt c, (sext x) -> true if (zext (trunc c)) != c && c < 0
  if (arg1->op == Op::VALUE
      && arg1->signed_value() < 0
      && arg2->op == Op::SEXT
      && !is_nbit_signed_value(arg1, arg2->args[0]->bitsize))
    return value_inst(1, 1);

  // For Boolean x, y: slt x, y -> and x, (not y)
  if (arg1->bitsize == 1)
    return build_inst(Op::AND, arg1, build_inst(Op::NOT, arg2));

  // For c' = (1 << c) - 1: slt (c' - 1), (and x, c') -> eq (and x, c'), c'
  if (arg1->op == Op::VALUE
      && arg2->op == Op::AND
      && arg2->args[1]->op == Op::VALUE
      && arg2->args[1]->value() == arg1->value() + 1
      && is_pow2(arg2->args[1]->value() + 1))
    return build_inst(Op::EQ, arg2, arg2->args[1]);

  return inst;
}

Inst *Simplify::simplify_sadd_overflow()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // sadd_overflow x, 0 -> false
  if (is_value_zero(arg2))
    return value_inst(0, 1);

  // sadd_overflow x, c -> slt (maxint - c), x when c > 0
  // sadd_overflow x, c -> slt x, (minint - c) when c < 0
  if (arg2->op == Op::VALUE)
    {
      __int128 c = arg2->signed_value();
      if (c > 0)
	{
	  unsigned __int128 maxint =
	    (((unsigned __int128)1) << (arg1->bitsize - 1)) - 1;
	  Inst *limit = value_inst(maxint - c, arg1->bitsize);
	  return build_inst(Op::SLT, limit, arg1);
	}
      else
	{
	  unsigned __int128 minint =
	    ((unsigned __int128)1) << (arg2->bitsize - 1);
	  Inst *limit = value_inst(minint - c, arg1->bitsize);
	  return build_inst(Op::SLT, arg1, limit);
	}
    }

  // sadd_overflow x, y is always false if x and y are zext/sext that expand
  // more than one bit, or constant that could have been extended in that
  // way. This is a common case for e.g. char/short arithmetic that is
  // promoted to int.
  if (is_ext(arg1) && is_ext(arg2))
    return value_inst(0, 1);

  return inst;
 }

Inst *Simplify::simplify_ssub_overflow()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // ssub_overflow 0, x -> x == minint
  if (is_value_zero(arg1))
    {
      unsigned __int128 minint = ((unsigned __int128)1) << (arg2->bitsize - 1);
      Inst *minint_inst = value_inst(minint, arg2->bitsize);
      return build_inst(Op::EQ, arg2, minint_inst);
    }

  // ssub_overflow x, 0 -> false
  if (is_value_zero(arg2))
    return value_inst(0, 1);

  // ssub_overflow x, c -> slt (minint + c), x when c > 0
  // ssub_overflow x, c -> slt x, (maxint + c) when c < 0
  if (arg2->op == Op::VALUE)
    {
      __int128 c = arg2->signed_value();
      if (c > 0)
	{
	  unsigned __int128 minint =
	    ((unsigned __int128)1) << (arg2->bitsize - 1);
	  Inst *limit = value_inst(minint + c, arg1->bitsize);
	  return build_inst(Op::SLT, arg1, limit);
	}
      else
	{
	  unsigned __int128 maxint =
	    (((unsigned __int128)1) << (arg1->bitsize - 1)) - 1;
	  Inst *limit = value_inst(maxint + c, arg1->bitsize);
	  return build_inst(Op::SLT, limit, arg1);
	}
    }

  // ssub_overflow x, y is always false if x and y are zext/sext that expand
  // more than one bit, or constant that could have been extended in that
  // way. This is a common case for e.g. char/short arithmetic that is
  // promoted to int.
  if (is_ext(arg1) && is_ext(arg2))
    return value_inst(0, 1);

  // For Boolean y: ssub_overflow x, (sext y) -> sadd_overflow x, (zext y)
  if (is_boolean_sext(arg2))
    {
      Inst *new_inst = build_inst(Op::ZEXT, arg2->args[0], arg2->args[1]);
      return build_inst(Op::SADD_OVERFLOW, arg1, new_inst);
    }

  return inst;
}

Inst *Simplify::simplify_smul_overflow()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // smul_overflow x, 0 -> false
  if (is_value_zero(arg2))
    return value_inst(0, 1);

  // smul_overflow x, 1 -> false
  if (is_value_one(arg2))
    return value_inst(0, 1);

  // smul_overflow x, -1 -> eq x, minint
  if (is_value_m1(arg2))
    {
      unsigned __int128 minint = ((unsigned __int128)1) << (arg1->bitsize - 1);
      Inst *minint_inst = value_inst(minint, arg1->bitsize);
      return build_inst(Op::EQ, arg1, minint_inst);
    }

  // smul_overflow x, c ->  or (lt x, minint / c), (lt maxint / c, x)
  if (arg2->op == Op::VALUE)
    {
      __int128 maxint = (((unsigned __int128)1) << (arg1->bitsize - 1)) - 1;
      __int128 minint = ((unsigned __int128)1) << (arg1->bitsize - 1);
      minint = (minint << (128 - arg1->bitsize)) >> (128 - arg1->bitsize);
      __int128 value = arg2->signed_value();
      Inst *hi = inst->bb->value_inst(maxint / value, arg2->bitsize);
      Inst *lo = inst->bb->value_inst(minint / value, arg2->bitsize);
      if (value < 0)
	std::swap(hi, lo);
      Inst *new_inst1 = build_inst(Op::SLT, arg1, lo);
      Inst *new_inst2 = build_inst(Op::SLT, hi, arg1);
      return build_inst(Op::OR, new_inst1, new_inst2);
    }

  // smul_overflow (sext x), (sext y) -> false if the extended x and y have
  // at least 2x the number of bits as x and y.
  if (arg1->op == Op::SEXT
      && arg1->bitsize >= 2 * arg1->args[0]->bitsize
      && arg2->op == Op::SEXT
      && arg2->bitsize >= 2 * arg2->args[0]->bitsize)
    return value_inst(0, 1);

  return inst;
}

Inst *Simplify::simplify_sub()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // sub x, x -> 0
  if (arg1 == arg2)
    return value_inst(0, inst->bitsize);

  // sub 0, x -> neg x
  // sub x, 0 -> x
  // sub x, c -> add x, -c
  if (is_value_zero(arg1))
    return build_inst(Op::NEG, arg2);
  if (is_value_zero(arg2))
    return arg1;
  if (arg2->op == Op::VALUE)
    {
      Inst *val = value_inst(-arg2->value(), inst->bitsize);
      return build_inst(Op::ADD, arg1, val);
    }

  // sub (neg x), (neg y) -> sub y, x
  // sub x, (neg y) -> add x, y
  // sub (neg x), y -> neg (add x, y)
  if (arg1->op == Op::NEG && arg2->op == Op::NEG)
    return build_inst(Op::SUB, arg2->args[0], arg1->args[0]);
  if (arg2->op == Op::NEG)
    return build_inst(Op::ADD, arg1, arg2->args[0]);
  if (arg1->op == Op::NEG)
    {
      Inst *add = build_inst(Op::ADD, arg1->args[0], arg2);
      return build_inst(Op::NEG, add);
    }

  // sub (mul x, c1), (mul x, c2) -> mul x, (c1 - c2)
  // The "multiplication" may be just x, which is then treated as x * 1.
  {
    auto [x1, c1] = get_mult(arg1);
    auto [x2, c2] = get_mult(arg2);
    if (x1 == x2)
      return build_inst(Op::MUL, x1, value_inst(c1 - c2, inst->bitsize));
  }

  // For Boolean y: sub x, (sext y) -> add x, (zext y)
  if (is_boolean_sext(arg2))
    {
      Inst *new_inst = build_inst(Op::ZEXT, arg2->args[0], arg2->args[1]);
      return build_inst(Op::ADD, arg1, new_inst);
    }

  // For Boolean x, y: sub x, y -> not (eq x, y)
  if (inst->bitsize == 1)
    return build_inst(Op::NOT, build_inst(Op::EQ, arg1, arg2));

  return inst;
}

Inst *Simplify::simplify_ite()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];
  Inst *const arg3 = inst->args[2];

  // ite 0, a, b -> b
  if (is_value_zero(arg1))
    return arg3;

  // ite 1, a, b -> a
  if (is_value_one(arg1))
    return arg2;

  // ite a, b, b -> b
  if (arg2 == arg3)
    return arg2;

  // ite a, 1, 0 -> zext a
  if (is_value_one(arg2) && is_value_zero(arg3))
    {
      if (inst->bitsize == 1)
	return arg1;
      return build_inst(Op::ZEXT, arg1, inst->bitsize);
    }

  // ite a, 0, 1 -> zext (not a)
  if (is_value_one(arg3) && is_value_zero(arg2))
    {
      Inst *cond = build_inst(Op::NOT, arg1);
      if (inst->bitsize == 1)
	return cond;
      return build_inst(Op::ZEXT, cond, inst->bitsize);
    }

  // ite a, -1, 0 -> sext a
  if (is_value_m1(arg2) && is_value_zero(arg3))
    {
      if (inst->bitsize == 1)
	return arg1;
      return build_inst(Op::SEXT, arg1, inst->bitsize);
    }

  // ite a, 0, -1 -> sext (not a)
  if (is_value_m1(arg3) && is_value_zero(arg2))
    {
      Inst *cond = build_inst(Op::NOT, arg1);
      if (inst->bitsize == 1)
	return cond;
      return build_inst(Op::SEXT, cond, inst->bitsize);
    }

  // ite (not c), a, b -> ite c, b, a
  if (arg1->op == Op::NOT)
    return build_inst(Op::ITE, arg1->args[0], arg3, arg2);

  // For Boolean y: ite x, y, 0 -> and x, y
  if (inst->bitsize == 1 && is_value_zero(arg3))
    return build_inst(Op::AND, arg1, arg2);

  // For Boolean y: ite x, y, 1 -> or (not x), y
  if (inst->bitsize == 1 && is_value_m1(arg3))
    return build_inst(Op::OR, build_inst(Op::NOT, arg1), arg2);

  // For Boolean y: ite x, 0, y -> and (not x), y
  if (inst->bitsize == 1 && is_value_zero(arg2))
    return build_inst(Op::AND, build_inst(Op::NOT, arg1), arg3);

  // For Boolean y: ite x, 1, y -> or x, y
  if (inst->bitsize == 1 && is_value_m1(arg2))
    return build_inst(Op::OR, arg1, arg3);

  // ite x, y, x -> and x, y
  if (arg3 == arg1)
    return build_inst(Op::AND, arg1, arg2);

  // ite x, y, (not x) -> or (not x), y
  if (arg3->op == Op::NOT && arg3->args[0] == arg1)
    return build_inst(Op::OR, arg3, arg2);

  // ite x, (not x), y -> and (not x), y
  if (arg2->op == Op::NOT && arg2->args[0] == arg1)
    return build_inst(Op::AND, arg2, arg3);

  // ite x, x, y -> or x, y
  if (arg2 == arg1)
    return build_inst(Op::OR, arg1, arg3);

  // ite x, (sext y), (sext z) -> sext (ite x, y, z)
  // ite x, (zext y), (zext z) -> zext (ite x, y, z)
  if ((arg2->op == Op::SEXT || arg2->op == Op::ZEXT)
      && arg3->op == arg2->op
      && arg2->args[0]->bitsize == arg3->args[0]->bitsize)
    {
      Inst *new_inst = build_inst(Op::ITE, arg1, arg2->args[0], arg3->args[0]);
      return build_inst(arg2->op, new_inst, arg2->args[1]);
    }

  // ite x, (sext y), c -> sext (ite x, y, (trunc c))
  // ite x, (zext y), c -> zext (ite x, y, (trunc c))
  if (arg3->op == Op::VALUE
      && ((arg2->op == Op::SEXT
	   && is_nbit_signed_value(arg3, arg2->args[0]->bitsize))
	  || (arg2->op == Op::ZEXT
	      && is_nbit_value(arg3, arg2->args[0]->bitsize))))
    {
      Inst *new_const = value_inst(arg3->value(), arg2->args[0]->bitsize);
      Inst *new_inst = build_inst(Op::ITE, arg1, arg2->args[0], new_const);
      return build_inst(arg2->op, new_inst, arg2->args[1]);
    }

  // ite x, c, (sext y) -> sext (ite x, (trunc c), y)
  // ite x, c, (zext y) -> zext (ite x, (trunc c), y)
  if (arg2->op == Op::VALUE
      && ((arg3->op == Op::SEXT
	   && is_nbit_signed_value(arg2, arg3->args[0]->bitsize))
	  || (arg3->op == Op::ZEXT
	      && is_nbit_value(arg2, arg3->args[0]->bitsize))))
    {
      Inst *new_const = value_inst(arg2->value(), arg3->args[0]->bitsize);
      Inst *new_inst = build_inst(Op::ITE, arg1, new_const, arg3->args[0]);
      return build_inst(arg3->op, new_inst, arg3->args[1]);
    }

  // ite (slt (neg x), x), x, (neg x) -> abs(x)
  if (arg1->op == Op::SLT
      && arg1->args[0] == arg3
      && arg1->args[1] == arg2
      && arg3->op == Op::NEG
      && arg3->args[0] == arg2)
    {
      Inst *new_inst = build_inst(Op::SLT, arg2, value_inst(0, inst->bitsize));
      return build_inst(Op::ITE, new_inst, arg3, arg2);
    }

  // ite (slt x, (neg x)), (neg x), x -> abs(x)
  if (arg1->op == Op::SLT
      && arg1->args[0] == arg3
      && arg1->args[1] == arg2
      && arg2->op == Op::NEG
      && arg2->args[0] == arg3)
    {
      Inst *new_inst = build_inst(Op::SLT, arg3, value_inst(0, inst->bitsize));
      return build_inst(Op::ITE, new_inst, arg2, arg3);
    }

  // ite x, (ite x, y, z), w -> ite x, y, w
  if (arg2->op == Op::ITE && arg2->args[0] == arg1)
    return build_inst(Op::ITE, arg1, arg2->args[1], arg3);

  // ite x, w, (ite x, y, z) -> ite x, w, z
  if (arg3->op == Op::ITE && arg3->args[0] == arg1)
    return build_inst(Op::ITE, arg1, arg2, arg3->args[2]);

  // ite w, (ite x, y, z), z -> ite (and w, x), y, z
  if (arg2->op == Op::ITE && arg2->args[2] == arg3)
    {
      Inst *new_inst = build_inst(Op::AND, arg1, arg2->args[0]);
      return build_inst(Op::ITE, new_inst, arg2->args[1], arg3);
    }

  // ite w, (ite x, y, z), y -> ite (or (not w), x), y, z
  if (arg2->op == Op::ITE && arg2->args[1] == arg3)
    {
      Inst *new_inst1 = build_inst(Op::NOT, arg1);
      Inst *new_inst2 = build_inst(Op::OR, new_inst1, arg2->args[0]);
      return build_inst(Op::ITE, new_inst2, arg3, arg2->args[2]);
    }

  // ite w, z, (ite x, y, z) -> ite (or w, (not x)), z, y
  if (arg3->op == Op::ITE && arg3->args[2] == arg2)
    {
      Inst *new_inst1 = build_inst(Op::NOT, arg3->args[0]);
      Inst *new_inst2 = build_inst(Op::OR, arg1, new_inst1);
      return build_inst(Op::ITE, new_inst2, arg2, arg3->args[1]);
    }

  // ite w, y, (ite x, y, z) -> ite (or w, x), y, z
  if (arg3->op == Op::ITE && arg3->args[1] == arg2)
    {
      Inst *new_inst = build_inst(Op::OR, arg1, arg3->args[0]);
      return build_inst(Op::ITE, new_inst, arg2, arg3->args[2]);
    }

  // ite c, (array_store x, y, z1), (array_store x, y, z2)
  //   -> array_store x, y, (ite c, z1, z2)
  // and similarly for array_set_flag, array_set_indef, array_set_size.
  if (arg2->op == arg3->op
      && (arg2->op == Op::ARRAY_STORE
	  || arg2->op == Op::ARRAY_SET_FLAG
	  || arg2->op == Op::ARRAY_SET_INDEF
	  || arg2->op == Op::ARRAY_SET_SIZE)
      && arg2->args[0] == arg3->args[0]
      && arg2->args[1] == arg3->args[1])
    {
      Inst *new_inst = build_inst(Op::ITE, arg1, arg2->args[2], arg3->args[2]);
      return build_inst(arg2->op, arg2->args[0], arg2->args[1], new_inst);
    }
  return inst;
}

Inst *Simplify::simplify_ite_ub()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];
  Inst *const arg3 = inst->args[2];

  // ite_ub 0, a, b -> b
  if (is_value_zero(arg1))
    return arg3;

  // ite_ub 1, a, b -> a
  if (is_value_one(arg1))
    return arg2;

  // ite_ub a, 1, 0 -> a
  if (is_value_one(arg2) && is_value_zero(arg3))
    return arg1;

  // ite_ub a, 0, 1 -> not a
  if (is_value_one(arg3) && is_value_zero(arg2))
    return build_inst(Op::NOT, arg1);

  // ite_ub a, b, b -> b
  if (arg2 == arg3)
    return arg2;

  return inst;
}

Inst *Simplify::simplify_ule()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // ule x, y -> not (ult y, x)
  return build_inst(Op::NOT, build_inst(Op::ULT, arg2, arg1));
}

Inst *Simplify::simplify_ult()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // ult x, x -> false
  if (arg1 == arg2)
    return value_inst(0, 1);

  // ult x, 0 -> false
  if (is_value_zero(arg2))
    return value_inst(0, 1);

  // ult x, 1 -> eq x, 0
  if (is_value_one(arg2))
    return build_inst(Op::EQ, arg1, value_inst(0, arg1->bitsize));

  // ult x, -1 -> ne x, -1
  if (is_value_m1(arg2))
    return build_inst(Op::NE, arg1, arg2);

  // ult 0, x -> not (eq x, 0)
  if (is_value_zero(arg1))
    return build_inst(Op::NOT, build_inst(Op::EQ, arg2, arg1));

  // ult -1, x -> false
  if (is_value_m1(arg1))
    return value_inst(0, 1);

  // ult (zext x), (zext y) -> ule x, y
  // ult (sext x), (sext y) -> ule x, y
  if (((arg1->op == Op::ZEXT && arg2->op == Op::ZEXT)
       || (arg1->op == Op::SEXT && arg2->op == Op::SEXT))
      && arg1->args[0]->bitsize == arg2->args[0]->bitsize)
    return build_inst(Op::ULT, arg1->args[0], arg2->args[0]);

  // ult (zext x), c -> ult x, (trunc c) if (zext (trunc c)) == c
  if (arg1->op == Op::ZEXT
      && arg2->op == Op::VALUE
      && is_nbit_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      return build_inst(Op::ULT, arg1->args[0], new_const);
    }

  // ult (sext x), c -> ult x, (trunc c) if (zext (trunc c)) == c && c >= 0
  if (arg1->op == Op::SEXT
      && arg2->op == Op::VALUE
      && is_nbit_value(arg2, arg1->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg2->value(), arg1->args[0]->bitsize);
      if (new_const->signed_value() >= 0)
	return build_inst(Op::ULT, arg1->args[0], new_const);
    }

  // ult c, (zext x) -> ult (trunc c), x if (zext (trunc c)) == c
  if (arg1->op == Op::VALUE
      && arg2->op == Op::ZEXT
      && is_nbit_value(arg1, arg2->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg1->value(), arg2->args[0]->bitsize);
      return build_inst(Op::ULT, new_const, arg2->args[0]);
    }

  // ult c, (sext x) -> ult (trunc c), x if (zext (trunc c)) == c && c >= 0
  if (arg1->op == Op::VALUE
      && arg2->op == Op::SEXT
      && is_nbit_value(arg1, arg2->args[0]->bitsize))
    {
      Inst *new_const = value_inst(arg1->value(), arg2->args[0]->bitsize);
      if (new_const->signed_value() >= 0)
	return build_inst(Op::ULT, new_const, arg2->args[0]);
    }

  // ult (zext x), c -> true if (zext (trunc c)) != c
  if (arg1->op == Op::ZEXT
      && arg2->op == Op::VALUE
      && !is_nbit_value(arg2, arg1->args[0]->bitsize))
    return value_inst(1, 1);

  // ult c, (zext x) -> false if (zext (trunc c)) != c
  if (arg1->op == Op::VALUE
      && arg2->op == Op::ZEXT
      && !is_nbit_value(arg1, arg2->args[0]->bitsize))
    return value_inst(0, 1);

  // ult x, (and x, y) -> false
  // ult y, (and x, y) -> false
  if (arg2->op == Op::AND
      && (arg2->args[0] == arg1 || arg2->args[1] == arg1))
    return value_inst(0, 1);

  // ult c, (sext x) -> slt x, 0 when c == (1 << (x->bitsize)) - 1
  if (arg2->op == Op::SEXT
      && is_value_signed_max(arg1, arg2->args[0]->bitsize))
    {
      Inst *zero = value_inst(0, arg2->args[0]->bitsize);
      return build_inst(Op::SLT, arg2->args[0], zero);
    }

  // ult (sext x), c -> sle 0, x when c == (1 << (x->bitsize))
  if (arg1->op == Op::SEXT
      && is_value_signed_min(arg2, arg1->args[0]->bitsize))
    {
      Inst *zero = value_inst(0, arg1->args[0]->bitsize);
      return build_inst(Op::SLE, zero, arg1->args[0]);
    }

  // For Boolean x, y: ult x, y -> and (not x), y
  if (arg1->bitsize == 1)
    return build_inst(Op::AND, build_inst(Op::NOT, arg1), arg2);

  // For c' = (1 << c) - 1: ult (c' - 1), (and x, c') -> eq (and x, c'), c'
  if (arg1->op == Op::VALUE
      && arg2->op == Op::AND
      && arg2->args[1]->op == Op::VALUE
      && arg2->args[1]->value() == arg1->value() + 1
      && is_pow2(arg2->args[1]->value() + 1))
    return build_inst(Op::EQ, arg2, arg2->args[1]);

  return inst;
}

Inst *Simplify::simplify_shl()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];

  // shl x, 0 -> x
  if (is_value_zero(arg2))
    return arg1;

  // shl x, c -> 0 if c >= bitsize
  if (arg2->op == Op::VALUE && arg2->value() >= inst->bitsize)
    return value_inst(0, inst->bitsize);

  // shl x, c -> mul x, (1 << c)
  if (arg2->op == Op::VALUE)
    {
      Inst *c =
	value_inst(((unsigned __int128)1) << arg2->value(), inst->bitsize);
      return build_inst(Op::MUL, arg1, c);
    }

  return inst;
}

Inst *simplify_memory(Inst *inst)
{
  uint64_t id = inst->args[0]->value();
  uint64_t addr = id << inst->bb->func->module->ptr_id_low;
  return inst->bb->value_inst(addr, inst->bb->func->module->ptr_bits);
}

Inst *simplify_extract_mem_id(Inst *inst)
{
  Inst *const arg1 = inst->args[0];

  uint32_t high = inst->bb->func->module->ptr_id_high;
  uint32_t low = inst->bb->func->module->ptr_id_low;
  Inst *new_inst = create_inst(Op::EXTRACT, arg1, high, low);
  new_inst->insert_before(inst);
  return simplify_inst(new_inst);
}

Inst *simplify_is_ub_mem_access0(Inst *inst)
{
  Inst *const start = inst->args[0];
  Inst *const prov = inst->args[1];

  // It is UB if the pointer provenance does not correspond to the address.
  uint32_t id_high = inst->bb->func->module->ptr_id_high;
  uint32_t id_low = inst->bb->func->module->ptr_id_low;
  Inst *start_mem_id = create_inst(Op::EXTRACT, start, id_high, id_low);
  start_mem_id->insert_before(inst);
  start_mem_id = simplify_inst(start_mem_id);
  Inst *is_ub = create_inst(Op::NE, prov, start_mem_id);
  is_ub->insert_before(inst);
  is_ub = simplify_inst(is_ub);
  return is_ub;
}

Inst *simplify_is_ub_mem_access1(Inst *inst)
{
  Inst *const end = inst->args[0];
  Inst *const prov = inst->args[1];

  // It is UB if the size overflows the offset field.
  uint32_t id_high = inst->bb->func->module->ptr_id_high;
  uint32_t id_low = inst->bb->func->module->ptr_id_low;
  Inst *end_mem_id = create_inst(Op::EXTRACT, end, id_high, id_low);
  end_mem_id->insert_before(inst);
  end_mem_id = simplify_inst(end_mem_id);
  Inst *is_ub = create_inst(Op::NE, prov, end_mem_id);
  is_ub->insert_before(inst);
  is_ub = simplify_inst(is_ub);
  return is_ub;
}

Inst *simplify_is_ub_mem_access2(Inst *inst, const std::map<uint64_t,uint64_t>& id2size)
{
  Inst *const end = inst->args[0];
  Inst *const prov = inst->args[1];

  // It is UB if the end is outside the memory object.
  // Note: ptr is within the memory object; otherwise, the provenance check
  // or the offset overflow check would have failed.
  Inst *mem_size = create_inst(Op::GET_MEM_SIZE, prov);
  mem_size->insert_before(inst);
  mem_size = simplify_mem_size(mem_size, id2size);
  uint32_t offset_high = inst->bb->func->module->ptr_offset_high;
  uint32_t offset_low = inst->bb->func->module->ptr_offset_low;
  Inst *offset = create_inst(Op::EXTRACT, end, offset_high, offset_low);
  offset->insert_before(inst);
  offset = simplify_inst(offset);
  Inst *is_ub = create_inst(Op::ULE, mem_size, offset);
  is_ub->insert_before(inst);
  is_ub = simplify_inst(is_ub);
  return is_ub;
}

Inst *simplify_is_ub_mem_overlap(Inst *inst)
{
  Inst *const src_ptr = inst->args[0];
  Inst *const dst_ptr = inst->args[1];
  Inst *const size = inst->args[2];
  assert(size->op == Op::VALUE);
  assert(size->value() > 1);
  Inst *new_size = inst->bb->value_inst(size->value() - 1, size->bitsize);

  Inst *src_end = create_inst(Op::ADD, src_ptr, new_size);
  src_end->insert_before(inst);
  src_end = simplify_inst(src_end);
  Inst *dst_end = create_inst(Op::ADD, dst_ptr, new_size);
  dst_end ->insert_before(inst);
  dst_end = simplify_inst(dst_end);

  Inst *cond1 = create_inst(Op::ULT, src_ptr, dst_ptr);
  cond1->insert_before(inst);
  cond1 = simplify_inst(cond1);
  Inst *cond2 = create_inst(Op::ULE, dst_ptr, src_end);
  cond2->insert_before(inst);
  cond2 = simplify_inst(cond2);
  Inst *is_overlap1 = create_inst(Op::AND, cond1, cond2);
  is_overlap1->insert_before(inst);
  is_overlap1 = simplify_inst(is_overlap1);

  Inst *cond3 = create_inst(Op::ULT, dst_ptr, src_ptr);
  cond3->insert_before(inst);
  cond3 = simplify_inst(cond3);
  Inst *cond4 = create_inst(Op::ULE, src_ptr, dst_end);
  cond4 ->insert_before(inst);
  cond4 = simplify_inst(cond4);
  Inst *is_overlap2 = create_inst(Op::AND, cond3, cond4);
  is_overlap2->insert_before(inst);
  is_overlap2 = simplify_inst(is_overlap2);

  Inst *is_overlap = create_inst(Op::OR, is_overlap1, is_overlap2);
  is_overlap->insert_before(inst);
  is_overlap = simplify_inst(is_overlap);
  return is_overlap;
}


bool is_phi_ext(Inst *phi)
{
  Inst *ext = nullptr;
  for (auto [inst, _] : phi->phi_args)
    {
      if (inst->op == Op::SEXT || inst->op == Op::ZEXT)
	{
	  ext = inst;
	  break;
	}
    }
  if (!ext)
    return false;

  // Check that all arguments are either a sign extension, a zero extension,
  // or a constant that retains the same value when truncated and extended.
  uint32_t bitsize = ext->args[0]->bitsize;
  for (auto [inst, _] : phi->phi_args)
    {
      if (inst->op == Op::VALUE)
	{
	  if (ext->op == Op::SEXT && is_nbit_signed_value(inst, bitsize))
	    ;
	  else if (ext->op == Op::ZEXT && is_nbit_value(inst, bitsize))
	    ;
	  else
	    return false;
	}
      else if (inst->op != ext->op || inst->args[0]->bitsize != bitsize)
	return false;
    }

  return true;
}

bool is_phi_not(Inst *phi)
{
  bool found_not = false;
  for (auto [inst, _] : phi->phi_args)
    {
      if (inst->op == Op::NOT)
	found_not = true;
      else if (inst->op != Op::VALUE)
	return false;
    }
  return found_not;
}

Inst *simplify_phi(Inst *phi)
{
  // phi [ not x, .1 ],  [ c, .2 ] -> not phi [x, .1], [c', .2 ]
  if (is_phi_not(phi))
    {
      Inst *new_phi = phi->bb->build_phi_inst(phi->bitsize);
      for (auto [inst, bb] : phi->phi_args)
	{
	  if (inst->op == Op::NOT)
	    inst = inst->args[0];
	  else
	    inst = bb->value_inst(~inst->value(), new_phi->bitsize);
	  new_phi->add_phi_arg(inst, bb);
	}
      Inst *new_inst = create_inst(Op::NOT, new_phi);
      new_inst->insert_before(phi->bb->first_inst);
      return new_inst;
    }

  // phi [ sext x, .1 ],  [ c, .2 ] -> sext phi [x, .1], [c', .2 ]
  // phi [ zext x, .1 ],  [ c, .2 ] -> zext phi [x, .1], [c', .2 ]
  if (is_phi_ext(phi))
    {
      Inst *ext = nullptr;
      for (auto [inst, _] : phi->phi_args)
	{
	  if (inst->op == Op::SEXT || inst->op == Op::ZEXT)
	    {
	      ext = inst;
	      break;
	    }
	}
      Inst *new_phi = phi->bb->build_phi_inst(ext->args[0]->bitsize);
      for (auto [inst, bb] : phi->phi_args)
	{
	  if (inst->op == Op::SEXT || inst->op == Op::ZEXT)
	    inst = inst->args[0];
	  else
	    inst = bb->value_inst(inst->value(), new_phi->bitsize);
	  new_phi->add_phi_arg(inst, bb);
	}
      Inst *new_inst = create_inst(ext->op, new_phi, phi->bitsize);
      new_inst->insert_before(phi->bb->first_inst);
      return new_inst;
    }

  // If phi only references itself or one other value it can be replaced by
  // that value, e.g. %2 = phi [ %1, .1] [ %2, .2] [%1, .3]
  Inst *inst = nullptr;
  for (auto phi_arg : phi->phi_args)
    {
      if (phi_arg.inst != phi)
	{
	  if (!inst)
	    inst = phi_arg.inst;
	  else if (phi_arg.inst != inst)
	    return phi;
	}
    }
  return inst;
}

bool extract_is_zero(Inst *inst, uint32_t high_val, uint32_t low_val, std::set<Inst*>& visited)
{
  if (visited.contains(inst))
    return true;
  visited.insert(inst);

  if (inst->op == Op::PHI)
    {
      for (auto [phi_arg, _] : inst->phi_args)
	{
	  if (!extract_is_zero(phi_arg, high_val, low_val, visited))
	    return false;
	}
      return true;
    }
  else if (inst->op == Op::ITE)
    return (extract_is_zero(inst->args[1], high_val, low_val, visited)
	    && extract_is_zero(inst->args[2], high_val, low_val, visited));
  else if (inst->op == Op::ZEXT)
    return low_val >= inst->args[0]->bitsize;
  else if (inst->op == Op::VALUE)
    {
      unsigned __int128 val = inst->value();
      val >>= low_val;
      val <<= (128 - inst->bitsize);
      val >>= (128 - inst->bitsize);
      return val == 0;
    }
  return false;
}

Inst *Simplify::simplify_extract()
{
  Inst *const arg1 = inst->args[0];
  Inst *const arg2 = inst->args[1];
  Inst *const arg3 = inst->args[2];

  const uint32_t high_val = arg2->value();
  const uint32_t low_val = arg3->value();

  // extract x -> x if the range completely cover x.
  if (low_val == 0 && high_val == arg1->bitsize - 1)
    return arg1;

  // "extract (extract x)" is changed to "extract x".
  if (arg1->op == Op::EXTRACT)
    {
      uint32_t arg_low_val = arg1->args[2]->value();
      Inst *high = value_inst(high_val + arg_low_val, 32);
      Inst *low = value_inst(low_val + arg_low_val, 32);
      return build_inst(Op::EXTRACT, arg1->args[0], high, low);
    }

  // Recursively change "extract (concat x, y)" to "extract x" or "extract y"
  // if the extraction only accesses bits from one of the arguments. It is
  // common for the memory flags to have a mix of Op::SEXT and Op::CONCAT,
  // so we recursively iterate on the Op::SEXT value too if the extraction
  // does not need any bits from the extended part.
  //
  // If the final extraction where the recursion stops is of the form
  //   sext (concat x, y)
  // and we extract the whole x, and some extension bits, then we simplify
  // this to
  //   sext x
  // as this is common, and the general simplifications below handle the
  // general case which is more expensive to run.
  if (arg1->op == Op::CONCAT || arg1->op == Op::SEXT)
    {
      Inst *arg = arg1;
      uint32_t hi_val = high_val;
      uint32_t lo_val = low_val;
      while (arg->op == Op::CONCAT || arg->op == Op::SEXT)
	{
	  if (arg->op == Op::CONCAT)
	    {
	      uint32_t low_bitsize = arg->args[1]->bitsize;
	      if (hi_val < low_bitsize)
		arg = arg->args[1];
	      else if (lo_val >= low_bitsize)
		{
		  hi_val -= low_bitsize;
		  lo_val -= low_bitsize;
		  arg = arg->args[0];
		}
	      else
		break;
	    }
	  else if (arg->op == Op::SEXT)
	    {
	      if (hi_val < arg->args[0]->bitsize)
		arg = arg->args[0];
	      else
		break;
	    }
	  else
	    break;
	}
      if (low_val == 0 && high_val == arg->bitsize - 1)
	return arg;
      if (arg->op == Op::SEXT
	  && arg->args[0]->op == Op::CONCAT
	  && lo_val == arg->args[0]->args[1]->bitsize)
	return build_inst(Op::SEXT, arg->args[0]->args[0], inst->bitsize);
      if (arg != arg1 || hi_val != high_val || lo_val != low_val)
	return build_inst(Op::EXTRACT, arg, hi_val, lo_val);
    }

  // Simplify "extract (sext/zext x)":
  //  * If it is only extracting from the extended bits, it is changed
  //    to a sext of the most significant bit of x, or 0 if the instruction
  //    is zext.
  //  * Otherwise, the relevant bits are extracted from x and then extended
  //    if needed.
  if (arg1->op == Op::SEXT || arg1->op == Op::ZEXT)
    {
      Inst *ext_arg = arg1->args[0];
      if (low_val >= ext_arg->bitsize)
	{
	  if (arg1->op == Op::ZEXT)
	    return value_inst(0, inst->bitsize);
	  else
	    {
	      Inst *idx = value_inst(ext_arg->bitsize - 1, 32);
	      Inst *new_inst = build_inst(Op::EXTRACT, ext_arg, idx, idx);
	      if (new_inst->bitsize < inst->bitsize)
		new_inst = build_inst(Op::SEXT, new_inst, inst->bitsize);
	      return new_inst;
	    }
	}
      else
	{
	  Inst *new_inst;
	  uint32_t new_high_val = std::min(high_val, ext_arg->bitsize - 1);
	  if (low_val == 0 && new_high_val == ext_arg->bitsize - 1)
	    new_inst = ext_arg;
	  else
	    new_inst = build_inst(Op::EXTRACT, ext_arg, new_high_val, low_val);
	  if (new_inst->bitsize < inst->bitsize)
	    new_inst = build_inst(arg1->op, new_inst, inst->bitsize);
	  return new_inst;
	}
    }

  // Simplify "extract (mul x, c)" where c is a power of two. This is the
  // same as x << c, so an extraction from the top part can be changed to
  // "extract x".
  if (arg1->op == Op::MUL && is_value_pow2(arg1->args[1]))
    {
      Inst *x = arg1->args[0];
      uint64_t c = ctz(arg1->args[1]->value());
      assert(c > 0 && c < arg1->bitsize);
      if (low_val >= c)
	{
	  Inst *high = value_inst(high_val - c, 32);
	  Inst *low = value_inst(low_val - c, 32);
	  return build_inst(Op::EXTRACT, x, high, low);
	}
    }

  // Simplify "extract (mul x, c)" where c can be written as c1 << c2.
  // Extraction from the bottom c2 bits is changed to 0.
  if (arg1->op == Op::MUL && arg1->args[1]->op == Op::VALUE)
    {
      uint64_t c2 = ctz(arg1->args[1]->value());
      if (c2 > 0)
	{
	  assert(c2 < arg1->bitsize);
	  if (high_val < c2)
	    return value_inst(0, inst->bitsize);
	}
    }

  // extract (and x, c) -> and (extract x), (extract c)
  // extract (or x, c) -> or (extract x), (extract c)
  if ((arg1->op == Op::AND || arg1->op == Op::OR)
      && arg1->args[1]->op == Op::VALUE)
    {
      Inst *extract_x = build_inst(Op::EXTRACT, arg1->args[0], arg2, arg3);
      Inst *extract_c = build_inst(Op::EXTRACT, arg1->args[1], arg2, arg3);
      return build_inst(arg1->op, extract_x, extract_c);
    }

  // We often have chains of concat (for vectors, structures, etc.), and
  // the extract only needs a few elements in the middle, which are not
  // handled by the previous "extract (concat x, y)" optimization.
  if (arg1->op == Op::CONCAT)
    {
      std::vector<Inst *> elems;
      flatten_concat(arg1, elems);

      if (low_val >= elems[0]->bitsize
	  || high_val < (arg1->bitsize - elems.back()->bitsize))
	{
	  uint32_t hi_val = high_val;
	  uint32_t lo_val = low_val;

	  int i;
	  for (i = 0; lo_val >= elems[i]->bitsize; i++)
	    {
	      hi_val -= elems[i]->bitsize;
	      lo_val -= elems[i]->bitsize;
	    }
	  Inst *arg = elems[i++];
	  for (; hi_val >= arg->bitsize; i++)
	    {
	      arg = build_inst(Op::CONCAT, elems[i], arg);
	    }

	  if (lo_val == 0 && hi_val == arg->bitsize - 1)
	    return arg;
	  return build_inst(Op::EXTRACT, arg, hi_val, lo_val);
	}
    }

  // Create a smaller concat where we have extracted the elements.
  if (arg1->op == Op::CONCAT)
    {
      Inst *low_elem = arg1->args[1];
      Inst *high_elem = arg1->args[0];
      assert(low_val < low_elem->bitsize);
      assert(high_val >= low_elem->bitsize);
      if (high_val != arg1->bitsize - 1)
	{
	  Inst *hi = value_inst(high_val - low_elem->bitsize, 32);
	  Inst *lo = value_inst(0, 32);
	  high_elem = build_inst(Op::EXTRACT, high_elem, hi, lo);
	}
      if (low_val != 0)
	{
	  Inst *hi = value_inst(low_elem->bitsize - 1, 32);
	  Inst *lo = arg3;
	  low_elem = build_inst(Op::EXTRACT, low_elem, hi, lo);
	}
      return build_inst(Op::CONCAT, high_elem, low_elem);
    }

  // extract (add x, c) -> extract x if the high_val least significant bits
  // of c are 0.
  if (arg1->op == Op::ADD
      && arg1->args[1]->op == Op::VALUE
      && (arg1->args[1]->value() << (127 - high_val)) == 0)
    return build_inst(Op::EXTRACT, arg1->args[0], arg2, arg3);

  // If arg1 is an Op::PHI or a chain of Op::ITE where the extracted part of
  // all arguments is 0, then we substitute the extraction with the constant 0.
  if (inst->bb->func->loop_unrolling_done)
    {
      std::set<Inst*> visited;
      if (extract_is_zero(arg1, high_val, low_val, visited))
	return value_inst(0, inst->bitsize);
    }

  // A sequence:
  //   %2 = zext x, #64
  //   %3 = add %2, #-1
  //   %4 = extract %3, #63, #63
  // is equivalent to:
  //   %4 = eq x, 0
  if (arg2->op == Op::VALUE
      && arg2->value() == arg1->bitsize - 1
      && arg3 == arg2
      && arg1->op == Op::ADD
      && is_value_m1(arg1->args[1])
      && arg1->args[0]->op == Op::ZEXT)
    {
      Inst *x = arg1->args[0]->args[0];
      Inst *zero = value_inst(0, x->bitsize);
      return build_inst(Op::EQ, x, zero);
    }

  // A sequence:
  //   %2 = zext x, #64
  //   %3 = neg %2
  //   %4 = extract %3, #63, #63
  // is equivalent to:
  //   %1 = eq x, 0
  //   %4 = not %1
  if (arg2->op == Op::VALUE
      && arg2->value() == arg1->bitsize - 1
      && arg3 == arg2
      && arg1->op == Op::NEG
      && arg1->args[0]->op == Op::ZEXT)
    {
      Inst *x = arg1->args[0]->args[0];
      Inst *zero = value_inst(0, x->bitsize);
      return build_inst(Op::NOT, build_inst(Op::EQ, x, zero));
    }

  // extract (memory ...) -> 0 if the high index is less than ptr_offset_bits.
  if (arg1->op == Op::MEMORY
      && arg2->value() < inst->bb->func->module->ptr_offset_bits)
    return value_inst(0, inst->bitsize);

  return inst;
}

Inst *simplify_is_const_mem(Inst *inst, const std::map<uint64_t,Inst *>& id2mem_inst, bool has_const_mem)
{
  // We know the memory is not const if the function does not have any const
  // memory.
  if (!has_const_mem)
    return inst->bb->value_inst(0, 1);

  if (inst->args[0]->op == Op::VALUE)
    {
      uint64_t id = inst->args[0]->value();
      if (id2mem_inst.contains(id))
	{
	  Inst *mem_inst = id2mem_inst.at(id);
	  uint32_t flags = mem_inst->args[2]->value();
	  bool is_const_mem = (flags & MEM_CONST) != 0;
	  return inst->bb->value_inst(is_const_mem, 1);
	}
    }
  return inst;
}

void destroy(Inst *inst)
{
  // Memory removal is done in memory-specific passes.
  if (inst->op == Op::MEMORY)
    return;

  destroy_instruction(inst);
}

// Return the ITE args, or nullptr if this is not an ITE instruction.
// Here, "zext x" of a boolean x is treated as the ITE instruction
// "ite x, 1, 0", and "sext x" is treated as "ite x, -1, 0".
std::tuple<Inst *, Inst *, Inst *> get_ite_args(Inst *inst)
{
  if (inst->op == Op::ITE)
    return {inst->args[0], inst->args[1], inst->args[2]};
  if (is_boolean_sext(inst))
    {
      Inst *val1 = inst->bb->value_inst(-1, inst->bitsize);
      Inst *val2 = inst->bb->value_inst(0, inst->bitsize);
      return {inst->args[0], val1, val2};
    }
  if (is_boolean_zext(inst))
    {
      Inst *val1 = inst->bb->value_inst(1, inst->bitsize);
      Inst *val2 = inst->bb->value_inst(0, inst->bitsize);
      return {inst->args[0], val1, val2};
    }
  return {nullptr, nullptr, nullptr};
}

bool is_value_chain__(Inst *inst, int depth = 0)
{
  // Limit how deep we search.
  const int depth_limit = 3;

  if (depth < depth_limit)
    {
      if (inst->op == Op::VALUE)
	return true;
      if (is_boolean_sext(inst) || is_boolean_zext(inst))
	return true;
      if (inst->op == Op::ITE)
	return is_value_chain__(inst->args[1], depth + 1)
	  && is_value_chain__(inst->args[2], depth + 1);
    }
  return false;
}

bool is_value_chain_(Inst *inst, int& nof_nonconst)
{
  if (inst->op == Op::VALUE)
    return true;
  if (is_boolean_sext(inst) || is_boolean_zext(inst))
    return true;
  if (inst->op == Op::ITE)
    {
      if (inst->args[1]->op == Op::ITE
	  && inst->args[2]->op == Op::ITE)
	return false;
      return is_value_chain_(inst->args[1], nof_nonconst)
	&& is_value_chain_(inst->args[2], nof_nonconst);
    }
  if (nof_nonconst == 0)
    {
      nof_nonconst++;
      return true;
    }
  return false;
}

// Return true if this is a chain of ITE instructions with VALUE arguments
// (where one element may be a non-VALUE). Here, "zext x" of a boolean x is
// treated as the ITE instruction "ite x, 1, 0", and "sext x" is treated as
// "ite x, -1, 0".
//
// Note: We are doing this optimization in an overly simplistic way, so it
// explodes on code like:
//   int f2(unsigned int x, unsigned int y)
//   {
//     int t = __builtin_popcount (x&y);
//     int t1 = __builtin_popcount (x|y);
//     return t + t1;
//    }
// when it recursively creates duplicated instructions. We therefore limit
// this optimization arbitrarily to handle small, simple cases, and phi-nodes
// where all except one argument is constant.
// TODO: Implement a better solution.
bool is_value_chain(Inst *inst)
{
  if (is_value_chain__(inst))
    return true;
  int nof_nonconst = 0;
  return is_value_chain_(inst, nof_nonconst);
}

// Recursively create and simplify instructions:
//   ite (op val1) (op val2)
// where op is the operation of inst. The recursion is done if pred is true
// for val1 and val2, and the instructions are built by gen.
Inst *Simplify::gen_ite_of_op(Inst *cond, Inst *val1, Inst *val2, bool(*pred)(Inst*, Inst*), const std::function<Inst *(Inst *, Inst *)>& gen, std::map<Inst*,Inst*>& cache)
{
  auto [v1_cond, v1_val1, v1_val2] = get_ite_args(val1);
  auto [v2_cond, v2_val1, v2_val2] = get_ite_args(val2);

  Inst *new_val1;
  if (cache.contains(val1))
    new_val1 = cache[val1];
  else
    {
      if (v1_cond && pred(v1_val1, v1_val2))
	new_val1 = gen_ite_of_op(v1_cond, v1_val1, v1_val2,
				 pred, gen, cache);
      else
	new_val1 = gen(inst, val1);
      cache.insert({val1, new_val1});
    }

  Inst *new_val2;
  if (cache.contains(val2))
    new_val2 = cache[val2];
  else
    {
      if (v2_cond && pred(v2_val1, v2_val2))
	new_val2 = gen_ite_of_op(v2_cond, v2_val1, v2_val2,
				 pred, gen, cache);
      else
	new_val2 = gen(inst, val2);
      cache.insert({val2, new_val2});
    }

  return build_inst(Op::ITE, cond, new_val1, new_val2);
}

bool pred1(Inst *val1, Inst *val2)
{
  return is_value_chain(val1) && is_value_chain(val2);
}

bool pred2(Inst *val1, Inst *val2)
{
  return is_value_zero(val1) || is_value_zero(val2);
}

bool pred3(Inst *val1, Inst *val2)
{
  return (is_value_zero(val1) || is_value_zero(val2)
	  || is_value_m1(val1) || is_value_m1(val2));
}

bool pred4(Inst *val1, Inst *val2)
{
  return (is_value_zero(val1) || is_value_zero(val2)
	  || is_value_m1(val1) || is_value_m1(val2)
	  || is_value_one(val1) || is_value_one(val2));
}

// If one argument is an ITE instruction where both values are
// constants, and the other argument is also a constant, then
// the instruction is constant-folded (if possible) into the ITE
// instruction. Here, "zext x" of a boolean x is treated as an
// ITE instruction "ite x, 1, 0", and "sext x" is treated as
// "ite x, -1, 0".
Inst *Simplify::simplify_over_ite_arg()
{
  auto gen0 =
    [this](Inst *inst, Inst *val) -> Inst *
    {
      return build_inst(inst->op, val);
    };

  auto gen1 =
    [this](Inst *inst, Inst *val) -> Inst *
    {
      if (inst->args[0] == inst->args[1])
	return build_inst(inst->op, val, val);
      else
	return build_inst(inst->op, val, inst->args[1]);
    };

  auto gen2 =
    [this](Inst *inst, Inst *val) -> Inst *
    {
      if (inst->args[0] == inst->args[1])
	return build_inst(inst->op, val, val);
      else
	return build_inst(inst->op, inst->args[0], val);
    };

  if (!inst->has_lhs())
    return inst;

  std::map<Inst*,Inst*> cache;
  if (inst->iclass() == Inst_class::iunary)
    {
      auto [cond, val1, val2] = get_ite_args(inst->args[0]);
      if (cond && pred1(val1, val2))
	return gen_ite_of_op(cond, val1, val2,
			     pred1, gen0, cache);
    }
  else if (inst->iclass() == Inst_class::ibinary
	   || inst->iclass() == Inst_class::icomparison)
    {
      Inst *const arg1 = inst->args[0];
      Inst *const arg2 = inst->args[1];
      auto [a1_cond, a1_val1, a1_val2] = get_ite_args(arg1);
      auto [a2_cond, a2_val1, a2_val2] = get_ite_args(arg2);

      if (inst->args[1]->op == Op::VALUE)
	{
	  if (a1_cond && pred1(a1_val1, a1_val2))
	    return gen_ite_of_op(a1_cond, a1_val1, a1_val2,
				 pred1, gen1, cache);
	}
      if (inst->args[0]->op == Op::VALUE)
	{
	  if (a2_cond && pred1(a2_val1, a2_val2))
	    return gen_ite_of_op(a2_cond, a2_val1, a2_val2,
				 pred1, gen2, cache);
	}

      // It makes sense to transform some binary instructions even if the
      // other argument is not constant. For example, AND if one of the ITE
      // values is 0 or -1.
      if (inst->op == Op::ADD
	  || inst->op == Op::SADD_OVERFLOW
	  || inst->op == Op::XOR)
	{
	  if (a1_cond && pred2(a1_val1, a1_val2))
	    return gen_ite_of_op(a1_cond, a1_val1, a1_val2,
				 pred2, gen1, cache);
	  if (a2_cond && pred2(a2_val1, a2_val2))
	    return gen_ite_of_op(a2_cond, a2_val1, a2_val2,
				 pred2, gen2, cache);
	}
      else if (inst->op == Op::AND || inst->op == Op::OR)
	{
	  if (a1_cond && pred3(a1_val1, a1_val2))
	    return gen_ite_of_op(a1_cond, a1_val1, a1_val2,
				 pred3, gen1, cache);
	  if (a2_cond && pred3(a2_val1, a2_val2))
	    return gen_ite_of_op(a2_cond, a2_val1, a2_val2,
				 pred3, gen2, cache);
	}
      else if (inst->op == Op::MUL || inst->op == Op::SMUL_OVERFLOW)
	{
	  if (a1_cond && pred4(a1_val1, a1_val2))
	    return gen_ite_of_op(a1_cond, a1_val1, a1_val2,
				 pred4, gen1, cache);
	  if (a2_cond && pred4(a2_val1, a2_val2))
	    return gen_ite_of_op(a2_cond, a2_val1, a2_val2,
				 pred4, gen2, cache);
	}
      else if (inst->op == Op::SUB || inst->op == Op::SSUB_OVERFLOW)
	{
	  if (a2_cond && pred2(a2_val1, a2_val2))
	    return gen_ite_of_op(a2_cond, a2_val1, a2_val2,
				 pred2, gen2, cache);
	}
    }

  return inst;
}

Inst *extract_vec_elem(Basic_block *bb, Inst *inst, uint32_t elem_bitsize, uint32_t idx)
{
  if (idx == 0 && inst->bitsize == elem_bitsize)
    return inst;
  assert(inst->bitsize % elem_bitsize == 0);
  Inst *high = bb->value_inst(idx * elem_bitsize + elem_bitsize - 1, 32);
  Inst *low = bb->value_inst(idx * elem_bitsize, 32);
  return bb->build_inst(Op::EXTRACT, inst, high, low);
}

// Return the element size to use for a vector phi if this is a vector phi.
// For this to be considered a vector phi, all uses must be an Op::EXTRACT
// of a size that divides the phi bitsize, and the extraction must be
// extracted from a correctly aligned position. We then return the smallest
// size of the extractions.
// TODO: We currently skip element size <= 8 as this is too aggressive when
// the phi is stored. This needs a better heuristic.
std::optional<uint32_t> get_phi_elem_bitsize(Inst *phi)
{
  assert(phi->op == Op::PHI);

  if (phi->bitsize < 32)
    return {};

  std::optional<uint32_t> elem_bitsize;
  for (auto use : phi->used_by)
    {
      if (use->op != Op::EXTRACT)
	return {};
      if (use->bitsize != 16 && use->bitsize != 32 && use->bitsize != 64)
	return {};
      if (elem_bitsize)
	{
	  if (use->bitsize != *elem_bitsize)
	    return {};
	  if (use->args[2]->value() % *elem_bitsize != 0)
	    return {};
	}
      else
	{
	  if (phi->bitsize % use->bitsize != 0)
	    return {};
	  if (use->args[2]->value() % use->bitsize != 0)
	    return {};
	  elem_bitsize = use->bitsize;
	}
    }

  return elem_bitsize;
}

Inst *split_phi(Inst *phi, uint64_t elem_bitsize, std::map<std::pair<Inst *, uint64_t>, std::vector<Inst *>>& cache)
{
  assert(phi->op == Op::PHI);
  if (phi->bitsize == elem_bitsize)
    return phi;
  Inst *res = nullptr;
  uint32_t nof_elem = phi->bitsize / elem_bitsize;
  std::vector<Inst *> phis;
  phis.reserve(nof_elem);
  for (uint64_t i = 0; i < nof_elem; i++)
    {
      Inst *inst = phi->bb->build_phi_inst(elem_bitsize);
      phis.push_back(inst);
      if (res)
	{
	  Inst *concat = create_inst(Op::CONCAT, inst, res);
	  if (res->op == Op::PHI)
	    {
	      if (phi->bb->first_inst)
		concat->insert_before(phi->bb->first_inst);
	      else
		phi->bb->insert_last(concat);
	    }
	  else
	    concat->insert_after(res);
	  res = concat;
	}
      else
	res = inst;
    }
  phi->replace_all_uses_with(res);

  for (auto [arg_inst, arg_bb] : phi->phi_args)
    {
      std::vector<Inst *>& split = cache[{arg_inst, elem_bitsize}];
      if (split.empty())
	{
	  for (uint64_t i = 0; i < nof_elem; i++)
	    {
	      Inst *inst =
		extract_vec_elem(arg_inst->bb, arg_inst, elem_bitsize, i);
	      split.push_back(inst);
	    }
	}
      for (uint64_t i = 0; i < nof_elem; i++)
	{
	  phis[i]->add_phi_arg(split[i], arg_bb);
	}
    }

  return res;
}

} // end anonymous namespace

Inst *constant_fold_inst(Inst *inst)
{
  if (inst->bitsize > 128)
    return inst;
  for (uint64_t i = 0; i < inst->nof_args; i++)
    {
      Inst *arg = inst->args[i];
      if (arg->op != Op::VALUE)
	return inst;
    }

  switch (inst->op)
    {
    case Op::ASHR:
      inst = cfold_ashr(inst);
      break;
    case Op::LSHR:
      inst = cfold_lshr(inst);
      break;
    case Op::SHL:
      inst = cfold_shl(inst);
      break;
    case Op::ADD:
      inst = cfold_add(inst);
      break;
    case Op::SUB:
      inst = cfold_sub(inst);
      break;
    case Op::AND:
      inst = cfold_and(inst);
      break;
    case Op::OR:
      inst = cfold_or(inst);
      break;
    case Op::XOR:
      inst = cfold_xor(inst);
      break;
    case Op::CONCAT:
      inst = cfold_concat(inst);
      break;
    case Op::EXTRACT:
      inst = cfold_extract(inst);
      break;
    case Op::MUL:
      inst = cfold_mul(inst);
      break;
    case Op::NE:
      inst = cfold_ne(inst);
      break;
    case Op::EQ:
      inst = cfold_eq(inst);
      break;
    case Op::NEG:
      inst = cfold_neg(inst);
      break;
    case Op::NOT:
      inst = cfold_not(inst);
      break;
    case Op::SEXT:
      inst = cfold_sext(inst);
      break;
    case Op::SLE:
      inst = cfold_sle(inst);
      break;
    case Op::SLT:
      inst = cfold_slt(inst);
      break;
    case Op::ULE:
      inst = cfold_ule(inst);
      break;
    case Op::ULT:
      inst = cfold_ult(inst);
      break;
    case Op::ZEXT:
      inst = cfold_zext(inst);
      break;
    default:
      break;
    }

  return inst;
}

Inst *Simplify::simplify()
{
  switch (inst->op)
    {
    case Op::ADD:
      inst = simplify_add();
      break;
    case Op::AND:
      inst = simplify_and();
      break;
    case Op::ASHR:
      inst = simplify_ashr();
      break;
    case Op::CONCAT:
      inst = simplify_concat();
      break;
    case Op::EQ:
      inst = simplify_eq();
      break;
    case Op::NE:
      inst = simplify_ne();
      break;
    case Op::EXTRACT:
      inst = simplify_extract();
      break;
    case Op::LSHR:
      inst = simplify_lshr();
      break;
    case Op::MOV:
      inst = simplify_mov();
      break;
    case Op::MUL:
      inst = simplify_mul();
      break;
    case Op::NEG:
      inst = simplify_neg();
      break;
    case Op::NOT:
      inst = simplify_not();
      break;
    case Op::OR:
      inst = simplify_or();
      break;
    case Op::SADD_OVERFLOW:
      inst = simplify_sadd_overflow();
      break;
    case Op::S2F:
      inst = simplify_s2f();
      break;
    case Op::U2F:
      inst = simplify_u2f();
      break;
    case Op::FEQ:
      inst = simplify_feq();
      break;
    case Op::FNE:
      inst = simplify_fne();
      break;
    case Op::SEXT:
      inst = simplify_sext();
      break;
    case Op::SLE:
      inst = simplify_sle();
      break;
    case Op::SLT:
      inst = simplify_slt();
      break;
    case Op::ITE:
      inst = simplify_ite();
      break;
    case Op::ITE_UB:
      inst = simplify_ite_ub();
      break;
    case Op::SHL:
      inst = simplify_shl();
      break;
    case Op::SMUL_OVERFLOW:
      inst = simplify_smul_overflow();
      break;
    case Op::SSUB_OVERFLOW:
      inst = simplify_ssub_overflow();
      break;
    case Op::SUB:
      inst = simplify_sub();
      break;
    case Op::ULE:
      inst = simplify_ule();
      break;
    case Op::ULT:
      inst = simplify_ult();
      break;
    case Op::XOR:
      inst = simplify_xor();
      break;
    case Op::ZEXT:
      inst = simplify_zext();
      break;
    default:
      break;
    }
  return inst;
}

Inst *simplify_inst(Inst *inst, Simplify_config *config)
{
  Inst *original_inst = inst;

  inst = constant_fold_inst(inst);
  if (inst != original_inst)
    return inst;

  // Commutative instructions should have constants as the 2nd argument.
  // This is enforced when the instruction is created, but this may change
  // when optimization passes modify the instructions.
  if (inst->is_commutative()
      && inst->args[0]->op == Op::VALUE
      && inst->args[1]->op != Op::VALUE)
    std::swap(inst->args[0], inst->args[1]);

  Simplify simplify(inst, config);
  inst = simplify.simplify();

  // simplify_over_ite_arg may give inconsistent results for phi-nodes and
  // Op::REGISTER, so it should only be run from check.cpp. We abuse
  // config for this, as it is always nullptr when not called from check.cpp.
  // TODO: Move this to check.cpp instead of abusing config.
  if (config)
    {
      Simplify simplify2(inst, config);
      inst = simplify2.simplify_over_ite_arg();
    }

  return inst;
}

void simplify_insts(Function *func)
{
  // Split vector phi-nodes into one phi per element.
  for (int i = func->bbs.size() - 1; i >= 0; i--)
    {
      Basic_block *bb = func->bbs[i];
      std::vector<std::pair<Inst *, uint32_t>> phis;
      for (auto phi : bb->phis)
	{
	  if (std::optional<uint32_t> elem_bitsize = get_phi_elem_bitsize(phi))
	    phis.push_back({phi, *elem_bitsize});
	}
      std::map<std::pair<Inst *, uint64_t>, std::vector<Inst *>> cache;
      for (auto [phi, elem_bitsize] : phis)
	split_phi(phi, elem_bitsize, cache);

      // Remove dead phi-nodes.
      std::vector<Inst *> dead_phis;
      for (auto phi : bb->phis)
	{
	  if (phi->used_by.empty())
	    dead_phis.push_back(phi);
	}
      for (auto phi : dead_phis)
	{
	  destroy_instruction(phi);
	}
    }

  for (Basic_block *bb : func->bbs)
    {
      if (!bb->phis.empty())
	{
	  std::vector<Inst*> dead_phis;
	  for (uint64_t i = 0; i < bb->phis.size(); i++)
	    {
	      Inst *phi = bb->phis[i];
	      Inst *res = simplify_phi(phi);
	      if (res != phi)
		phi->replace_all_uses_with(res);
	      if (phi->used_by.empty())
		dead_phis.push_back(phi);
	    }
	  for (auto phi : dead_phis)
	    {
	      destroy(phi);
	    }
	}
      for (Inst *inst = bb->first_inst; inst;)
	{
	  Inst *next_inst = inst->next;
	  if (inst->has_lhs())
	    {
	      if (!inst->used_by.empty())
		{
		  Inst *res = simplify_inst(inst);
		  if (res != inst)
		    {
		      inst->replace_all_uses_with(res);
		      destroy(inst);
		    }
		}
	      else
		destroy(inst);
	    }
	  inst = next_inst;
	}
    }
}

void simplify_insts(Module *module)
{
  for (auto func : module->functions)
    simplify_insts(func);
}

void simplify_mem(Function *func)
{
  std::map<uint64_t,Inst *> id2mem_inst;
  std::map<uint64_t,uint64_t> id2size;
  bool has_const_mem = false;
  for (Inst *inst = func->bbs[0]->first_inst; inst; inst = inst->next)
    {
      if (inst->op == Op::MEMORY)
	{
	  uint64_t id = inst->args[0]->value();
	  uint64_t size = inst->args[1]->value();
	  uint32_t flags = inst->args[2]->value();
	  assert(!id2mem_inst.contains(id));
	  id2mem_inst[id] = inst;
	  id2size[id] = size;

	  has_const_mem |= (flags & MEM_CONST) != 0;
	}
    }

  for (Basic_block *bb : func->bbs)
    {
      if (!bb->phis.empty())
	{
	  std::vector<Inst*> dead_phis;
	  for (uint64_t i = 0; i < bb->phis.size(); i++)
	    {
	      Inst *phi = bb->phis[i];
	      Inst *res = simplify_phi(phi);
	      if (res != phi)
		phi->replace_all_uses_with(res);
	      if (phi->used_by.empty())
		dead_phis.push_back(phi);
	    }
	  for (auto phi : dead_phis)
	    {
	      destroy(phi);
	    }
	}
      for (Inst *inst = bb->first_inst; inst;)
	{
	  Inst *next_inst = inst->next;

	  if (inst->has_lhs() && inst->used_by.empty())
	    {
	      destroy(inst);
	      inst = next_inst;
	      continue;
	    }

	  Inst *res;
	  switch (inst->op)
	    {
	    case Op::IS_CONST_MEM:
	      res = simplify_is_const_mem(inst, id2mem_inst, has_const_mem);
	      break;
	    case Op::GET_MEM_SIZE:
	      res = simplify_mem_size(inst, id2size);
	      break;
	    case Op::IS_UB_MEM_ACCESS0:
	      res = simplify_is_ub_mem_access0(inst);
	      break;
	    case Op::IS_UB_MEM_ACCESS1:
	      res = simplify_is_ub_mem_access1(inst);
	      break;
	    case Op::IS_UB_MEM_ACCESS2:
	      res = simplify_is_ub_mem_access2(inst, id2size);
	      break;
	    case Op::IS_UB_MEM_OVERLAP:
	      res = simplify_is_ub_mem_overlap(inst);
	      break;
	    case Op::SET_MEM_SIZE:
	      // Remove the size value for an ID when the size changes -- we
	      // are iterating in reverse post order, so this prevents use
	      // of incorrect values.
	      // Note: We must remove the value (i.e. not update it) as
	      // some future blocks may use the old value if they are later
	      // in the iteration order, but not dominated by this BB.
	      if (inst->args[0]->op == Op::VALUE)
		{
		  uint64_t id = inst->args[0]->value();
		  id2size.erase(id);
		}
	      else
		id2size.clear();
	      res = inst;
	      break;
	    case Op::SET_MEM_STATE:
	      id2size.clear();
	      res = inst;
	      break;
	    case Op::MEMORY:
	      res = simplify_memory(inst);
	      break;
	    case Op::EXTRACT_MEM_ID:
	      res = simplify_extract_mem_id(inst);
	      break;
	    default:
	      res = simplify_inst(inst);
	      break;
	    }
	  if (res != inst)
	    {
	      inst->replace_all_uses_with(res);
	      destroy(inst);
	    }

	  inst = next_inst;
	}
    }
}

void simplify_mem(Module *module)
{
  for (auto func : module->functions)
    simplify_mem(func);
}

} // end namespace smtgcc

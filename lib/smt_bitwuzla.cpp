#include "config.h"

#if HAVE_LIBBITWUZLA
#include <cassert>
#include <cinttypes>
#include <bitwuzla/cpp/bitwuzla.h>

#include "smtgcc.h"

using namespace bitwuzla;
using namespace std::string_literals;

namespace smtgcc {

namespace {

class Converter {
  std::map<const Inst *, Term> inst2array;
  std::map<const Inst *, Term> inst2bv;
  std::map<const Inst *, Term> inst2fp;
  std::map<const Inst *, Term> inst2bool;

  Sort fp_sort(uint32_t bitsize);
  Term bv_canonical_nan(uint32_t bitsize);
  Term bv_is_nan(Term bv, uint32_t bitsize);
  Term ite(Term c, Term a, Term b);
  void build_bv_comparison_smt(const Inst *inst);
  void build_fp_comparison_smt(const Inst *inst);
  void build_memory_state_smt(const Inst *inst);
  void build_bv_unary_smt(const Inst *inst);
  void build_fp_unary_smt(const Inst *inst);
  void build_bv_binary_smt(const Inst *inst);
  void build_fp_binary_smt(const Inst *inst);
  void build_ternary_smt(const Inst *inst);
  void build_conversion_smt(const Inst *inst);
  void build_solver_smt(const Inst *inst);
  void build_special_smt(const Inst *inst);
  void build_smt(const Inst *inst);
  void convert_function();

  TermManager& tm;
  Bitwuzla& solver;
  const Function *func;

public:
  Converter(TermManager& tm, Bitwuzla& solver, const Function *func)
    : tm{tm}
    , solver{solver}
    , func{func}
  {
    rm_rne = tm.mk_rm_value(RoundingMode::RNE);
    rm_rtz = tm.mk_rm_value(RoundingMode::RTZ);
    convert_function();
  }
  Term inst_as_array(const Inst *inst);
  Term inst_as_bv(const Inst *inst);
  Term inst_as_fp(const Inst *inst);
  Term inst_as_bool(const Inst *inst);

  std::vector<std::pair<Term, Term>> print;

  Result_state src;
  Result_state tgt;
  Result_state_verify ver;

  std::vector<Term> input;
  std::vector<Term> fp_constraints;

  // Floating-point instructions we know are not non-canonical NaN.
  std::set<const Inst*> fp_canonical;

  Term rm_rne;
  Term rm_rtz;
};

Sort Converter::fp_sort(uint32_t bitsize)
{
  auto [exp_size, sig_size] = fp_exp_sig_size(bitsize);
  return tm.mk_fp_sort(exp_size, sig_size);
}

// Returns a Term representing the canonical NaN as a bitvector.
Term Converter::bv_canonical_nan(uint32_t bitsize)
{
  unsigned __int128 value = canonical_nan_value(bitsize);
  uint64_t low = value;
  uint64_t high = value >> 64;
  if (bitsize > 64)
    {
      Sort lo_sort = tm.mk_bv_sort(64);
      Term lo = tm.mk_bv_value_uint64(lo_sort, low);
      Sort hi_sort = tm.mk_bv_sort(bitsize - 64);
      Term hi = tm.mk_bv_value_uint64(hi_sort, high);
      return  tm.mk_term(Kind::BV_CONCAT, {hi, lo});
    }
  else
    {
      Sort lo_sort = tm.mk_bv_sort(bitsize);
      return tm.mk_bv_value_uint64(lo_sort, low);
    }
}

Term Converter::bv_is_nan(Term bv, uint32_t bitsize)
{
  auto [exp_size, sig_size] = fp_exp_sig_size(bitsize);
  uint32_t exp_hi = bitsize - 2;
  uint32_t exp_lo = sig_size - 1;
  Term exp = tm.mk_term(Kind::BV_EXTRACT, {bv}, {exp_hi, exp_lo});
  Term sig = tm.mk_term(Kind::BV_EXTRACT, {bv}, {sig_size - 2, 0});
  Sort exp_sort = tm.mk_bv_sort(exp_size);
  Sort sig_sort = tm.mk_bv_sort(sig_size - 1);
  Term m1 = tm.mk_bv_ones(exp_sort);
  Term zero = tm.mk_bv_zero(sig_sort);
  Term exp_is_m1 = tm.mk_term(Kind::EQUAL, {exp, m1});
  Term sig_is_nonzero = tm.mk_term(Kind::DISTINCT, {sig, zero});
  return tm.mk_term(Kind::AND, {exp_is_m1, sig_is_nonzero});
}

Term Converter::ite(Term c, Term a, Term b)
{
  if (a == b)
    return a;
  return tm.mk_term(Kind::ITE, {c, a, b});
}

Term Converter::inst_as_array(const Inst *inst)
{
  return inst2array.at(inst);
}

Term Converter::inst_as_bv(const Inst *inst)
{
  auto I = inst2bv.find(inst);
  if (I != inst2bv.end())
    return I->second;

  if (inst->bitsize == 1)
    {
      // We do not have a bitvector value for inst. This means there must
      // be a Boolean value for this instruction. Convert it to a bitvector.
      Sort bv1 = tm.mk_bv_sort(1);
      Term term =
	ite(inst2bool.at(inst), tm.mk_bv_one(bv1), tm.mk_bv_zero(bv1));
      inst2bv.emplace(inst, term);
      return term;
    }
  else
    {
      // We do not have a bitvector value for inst. This means there must
      // be a floating-point value for this instruction. Convert it to a
      // bitvector.
      Term fp = inst2fp.at(inst);
      char sign_name[100];
      sprintf(sign_name, ".sign%" PRIu32, inst->id);
      char exp_name[100];
      sprintf(exp_name, ".exp%" PRIu32, inst->id);
      char sig_name[100];
      sprintf(sig_name, ".sig%" PRIu32, inst->id);
      auto [exp_size, sig_size] = fp_exp_sig_size(inst->bitsize);
      Term sign_bits = tm.mk_const(tm.mk_bv_sort(1), sign_name);
      Term exp_bits  = tm.mk_const(tm.mk_bv_sort(exp_size), exp_name);
      Term sig_bits  = tm.mk_const(tm.mk_bv_sort(sig_size - 1), sig_name);
      Term fp2 = tm.mk_term(Kind::FP_FP, {sign_bits, exp_bits, sig_bits});
      Term bv = tm.mk_term(Kind::BV_CONCAT, {sign_bits, exp_bits, sig_bits});
      fp_constraints.emplace_back(tm.mk_term(Kind::EQUAL, {fp, fp2}));
      Term is_nan = bv_is_nan(bv, inst->bitsize);
      Term bv_nan = bv_canonical_nan(inst->bitsize);
      Term res = ite(is_nan, bv_nan, bv);
      fp_canonical.insert(inst);
      inst2bv.emplace(inst, res);
      return res;
    }
}

Term Converter::inst_as_bool(const Inst *inst)
{
  assert(inst->bitsize == 1);
  auto I = inst2bool.find(inst);
  if (I != inst2bool.end())
    return I->second;

  // We do not have a Boolean value for inst. This means there must be
  // a bitvector value for this instruction. Convert it to a Boolean.
  Term bv = inst2bv.at(inst);
  Sort bv1 = tm.mk_bv_sort(1);
  Term term = tm.mk_term(Kind::EQUAL, {bv, tm.mk_bv_one(bv1)});
  if (bv.is_value())
    term = solver.simplify(term);
  inst2bool.emplace(inst, term);
  return term;
}

Term Converter::inst_as_fp(const Inst *inst)
{
  auto I = inst2fp.find(inst);
  if (I != inst2fp.end())
    return I->second;

  // We do not have a floating-point value for inst. This means there must
  // be a bitvector value for this instruction. Convert it to floating
  // point.
  Term bv = inst2bv.at(inst);
  auto [exp_size, sig_size] = fp_exp_sig_size(inst->bitsize);
  Term fp = tm.mk_term(Kind::FP_TO_FP_FROM_BV, {bv}, {exp_size, sig_size});
  if (bv.is_value())
    fp = solver.simplify(fp);
  inst2fp.emplace(inst, fp);
  return fp;
}

void Converter::build_bv_comparison_smt(const Inst *inst)
{
  assert(inst->nof_args == 2);

  if (inst->args[0]->bitsize == 1
      && (inst->op == Op::EQ || inst->op == Op::NE)
      && (inst2bool.contains(inst->args[0])
	  && inst2bool.contains(inst->args[1])))
    {
      Term arg1 = inst_as_bool(inst->args[0]);
      Term arg2 = inst_as_bool(inst->args[1]);

      if (inst->op == Op::EQ)
	inst2bool.emplace(inst, tm.mk_term(Kind::EQUAL, {arg1, arg2}));
      else
	inst2bool.emplace(inst, tm.mk_term(Kind::DISTINCT, {arg1, arg2}));
      return;
    }

  Term arg1 = inst_as_bv(inst->args[0]);
  Term arg2 = inst_as_bv(inst->args[1]);
  switch (inst->op)
    {
    case Op::EQ:
      inst2bool.emplace(inst, tm.mk_term(Kind::EQUAL, {arg1, arg2}));
      break;
    case Op::NE:
      inst2bool.emplace(inst, tm.mk_term(Kind::DISTINCT, {arg1, arg2}));
      break;
    case Op::SLE:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_SLE, {arg1, arg2}));
      break;
    case Op::SLT:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_SLT, {arg1, arg2}));
      break;
    case Op::ULE:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_ULE, {arg1, arg2}));
      break;
    case Op::ULT:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_ULT, {arg1, arg2}));
      break;
    default:
      throw Not_implemented("build_comparison_smt: "s + inst->name());
    }
}

void Converter::build_fp_comparison_smt(const Inst *inst)
{
  assert(inst->nof_args == 2);

  Term arg1 = inst_as_fp(inst->args[0]);
  Term arg2 = inst_as_fp(inst->args[1]);
  switch (inst->op)
    {
    case Op::FEQ:
      inst2bool.emplace(inst, tm.mk_term(Kind::FP_EQUAL, {arg1, arg2}));
      break;
    case Op::FNE:
      {
	Term eq = tm.mk_term(Kind::FP_EQUAL, {arg1, arg2});
	inst2bool.emplace(inst, tm.mk_term(Kind::NOT, {eq}));
      }
      break;
    case Op::FLE:
      inst2bool.emplace(inst, tm.mk_term(Kind::FP_LEQ, {arg1, arg2}));
      break;
    case Op::FLT:
      inst2bool.emplace(inst, tm.mk_term(Kind::FP_LT, {arg1, arg2}));
      break;
    default:
      throw Not_implemented("build_comparison_smt: "s + inst->name());
    }
}

void Converter::build_memory_state_smt(const Inst *inst)
{
  switch (inst->op)
    {
    case Op::MEM_ARRAY:
      {
	Sort address_sort = tm.mk_bv_sort(func->module->ptr_bits);
	Sort byte_sort = tm.mk_bv_sort(8);
	Sort array_sort = tm.mk_array_sort(address_sort, byte_sort);
	Term memory = tm.mk_const(array_sort, ".memory");
	inst2array.emplace(inst, memory);
      }
      break;
    case Op::MEM_FLAG_ARRAY:
      {
	Sort address_sort = tm.mk_bv_sort(func->module->ptr_bits);
	Sort bit_sort = tm.mk_bool_sort();
	Sort array_sort = tm.mk_array_sort(address_sort, bit_sort);
	Term memory_flag = tm.mk_const_array(array_sort, tm.mk_false());
	inst2array.emplace(inst, memory_flag);
      }
      break;
    case Op::MEM_SIZE_ARRAY:
      {
	uint32_t ptr_id_bits = func->module->ptr_id_bits;
	uint32_t ptr_offset_bits = func->module->ptr_offset_bits;
	Sort id_sort = tm.mk_bv_sort(ptr_id_bits);
	Sort offset_sort = tm.mk_bv_sort(ptr_offset_bits);
	Sort array_sort = tm.mk_array_sort(id_sort, offset_sort);
	Term memory_size =
	  tm.mk_const_array(array_sort, tm.mk_bv_zero(offset_sort));
	inst2array.emplace(inst, memory_size);
      }
      break;
    case Op::MEM_INDEF_ARRAY:
      {
	Sort address_sort = tm.mk_bv_sort(func->module->ptr_bits);
	Sort byte_sort = tm.mk_bv_sort(8);
	Sort array_sort = tm.mk_array_sort(address_sort, byte_sort);
	Term memory_indef =
	  tm.mk_const_array(array_sort, tm.mk_bv_zero(byte_sort));
	inst2array.emplace(inst, memory_indef);
      }
      break;
    default:
      throw Not_implemented("build_memory_state_smt: "s + inst->name());
    }
}

void Converter::build_bv_unary_smt(const Inst *inst)
{
  assert(inst->nof_args == 1);

  // Perform the NOT operation as Boolean if the argument is Boolean. This
  // avoids multiple conversions between bitvector and Boolean for the
  // typical case where 1-bit values are used in logical expressions.
  if (inst->bitsize == 1
      && inst->op == Op::NOT
      && inst2bool.contains(inst->args[0]))
    {
      Term arg1 = inst_as_bool(inst->args[0]);
      inst2bool.emplace(inst, tm.mk_term(Kind::NOT, {arg1}));
      return;
    }

  switch (inst->op)
    {
    case Op::IS_INF:
      {
	Term arg1 = inst_as_fp(inst->args[0]);
	inst2bool.emplace(inst, tm.mk_term(Kind::FP_IS_INF, {arg1}));
	return;
      }
    case Op::IS_NAN:
      {
	Term arg1 = inst_as_fp(inst->args[0]);
	inst2bool.emplace(inst, tm.mk_term(Kind::FP_IS_NAN, {arg1}));
	return;
      }
    case Op::IS_NONCANONICAL_NAN:
      {
	Term bv = inst_as_bv(inst->args[0]);
	if (fp_canonical.contains(inst))
	  {
	    inst2bool.emplace(inst, tm.mk_false());
	    return;
	  }
	Term is_nan = bv_is_nan(bv, inst->args[0]->bitsize);
	Term bv_nan = bv_canonical_nan(inst->args[0]->bitsize);
	Term is_noncanonical = tm.mk_term(Kind::DISTINCT, {bv, bv_nan});
	Term res = tm.mk_term(Kind::AND, {is_nan, is_noncanonical});
	inst2bool.emplace(inst, res);
	return;
      }
    case Op::IS_SUBNORMAL:
      {
	Term arg1 = inst_as_fp(inst->args[0]);
	inst2bool.emplace(inst, tm.mk_term(Kind::FP_IS_SUBNORMAL, {arg1}));
	return;
      }
    default:
      break;
    }

  Term arg1 = inst_as_bv(inst->args[0]);
  switch (inst->op)
    {
    case Op::MOV:
      inst2bv.emplace(inst, arg1);
      break;
    case Op::NEG:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_NEG, {arg1}));
      break;
    case Op::NOT:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_NOT, {arg1}));
      break;
    default:
      throw Not_implemented("build_bv_unary_smt: "s + inst->name());
    }
}

void Converter::build_fp_unary_smt(const Inst *inst)
{
  Term arg1 = inst_as_fp(inst->args[0]);
  switch (inst->op)
    {
    case Op::FABS:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_ABS, {arg1}));
      break;
    case Op::FNEG:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_NEG, {arg1}));
      break;
    case Op::NAN:
      {
	Sort sort = fp_sort(inst->args[0]->value());
	inst2fp.emplace(inst, tm.mk_fp_nan(sort));
      }
      break;
    default:
      throw Not_implemented("build_fp_unary_smt: "s + inst->name());
    }
}

void Converter::build_bv_binary_smt(const Inst *inst)
{
  assert(inst->nof_args == 2);

  switch (inst->op)
    {
    case Op::ARRAY_GET_FLAG:
      {
	Term arg1 = inst_as_array(inst->args[0]);
	Term arg2 = inst_as_bv(inst->args[1]);
	inst2bool.emplace(inst, tm.mk_term(Kind::ARRAY_SELECT, {arg1, arg2}));
      }
      return;
    case Op::ARRAY_GET_SIZE:
    case Op::ARRAY_GET_INDEF:
    case Op::ARRAY_LOAD:
      {
	Term arg1 = inst_as_array(inst->args[0]);
	Term arg2 = inst_as_bv(inst->args[1]);
	inst2bv.emplace(inst, tm.mk_term(Kind::ARRAY_SELECT, {arg1, arg2}));
      }
      return;
    default:
      break;
    }

  // Perform AND/OR/XOR operations as Boolean if at least one of the
  // arguments are Boolean. This avoids multiple conversions between
  // bitvector and Boolean for the typical case where 1-bit values
  // are used in logical expressions.
  if (inst->bitsize == 1 &&
      (inst->op == Op::AND
       || inst->op == Op::OR
       || inst->op == Op::XOR)
      && (inst2bool.contains(inst->args[0])
	  || inst2bool.contains(inst->args[1])))
    {
      Term arg1 = inst_as_bool(inst->args[0]);
      Term arg2 = inst_as_bool(inst->args[1]);
      if (inst->op == Op::AND)
	inst2bool.emplace(inst, tm.mk_term(Kind::AND, {arg1, arg2}));
      else if (inst->op == Op::OR)
	inst2bool.emplace(inst, tm.mk_term(Kind::OR, {arg1, arg2}));
      else
	inst2bool.emplace(inst, tm.mk_term(Kind::XOR, {arg1, arg2}));
      return;
    }

  Term arg1 = inst_as_bv(inst->args[0]);
  Term arg2 = inst_as_bv(inst->args[1]);
  switch (inst->op)
    {
    case Op::ADD:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_ADD, {arg1, arg2}));
      break;
    case Op::SUB:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_SUB, {arg1, arg2}));
      break;
    case Op::MUL:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_MUL, {arg1, arg2}));
      break;
    case Op::SDIV:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_SDIV, {arg1, arg2}));
      break;
    case Op::UDIV:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_UDIV, {arg1, arg2}));
      break;
    case Op::SADD_OVERFLOW:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_SADD_OVERFLOW, {arg1, arg2}));
      break;
    case Op::SMUL_OVERFLOW:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_SMUL_OVERFLOW, {arg1, arg2}));
      break;
    case Op::SREM:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_SREM, {arg1, arg2}));
      break;
    case Op::SSUB_OVERFLOW:
      inst2bool.emplace(inst, tm.mk_term(Kind::BV_SSUB_OVERFLOW, {arg1, arg2}));
      break;
    case Op::UREM:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_UREM, {arg1, arg2}));
      break;
    case Op::ASHR:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_ASHR, {arg1, arg2}));
      break;
    case Op::LSHR:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_SHR, {arg1, arg2}));
      break;
    case Op::SHL:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_SHL, {arg1, arg2}));
      break;
    case Op::AND:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_AND, {arg1, arg2}));
      break;
    case Op::OR:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_OR, {arg1, arg2}));
      break;
    case Op::XOR:
      inst2bv.emplace(inst, tm.mk_term(Kind::BV_XOR, {arg1, arg2}));
      break;
    case Op::CONCAT:
      {
	// We may concatenate two large constants that cannot be constant
	// folded at IR level (as the IR limits constant width to 128 bits),
	// so we we fold it here to get nicer SMT2 code when debugging.
	Term concat = tm.mk_term(Kind::BV_CONCAT, {arg1, arg2});
	if (arg1.is_value() && arg2.is_value())
	  concat = solver.simplify(concat);
	inst2bv.emplace(inst, concat);
      }
      break;
    default:
      throw Not_implemented("build_binary_smt: "s + inst->name());
    }
}

void Converter::build_fp_binary_smt(const Inst *inst)
{
  assert(inst->nof_args == 2);
  Term arg1 = inst_as_fp(inst->args[0]);
  Term arg2 = inst_as_fp(inst->args[1]);
  switch (inst->op)
    {
    case Op::FADD:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_ADD, {rm_rne, arg1, arg2}));
      break;
    case Op::FSUB:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_SUB, {rm_rne, arg1, arg2}));
      break;
    case Op::FMUL:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_MUL, {rm_rne, arg1, arg2}));
      break;
    case Op::FDIV:
      inst2fp.emplace(inst, tm.mk_term(Kind::FP_DIV, {rm_rne, arg1, arg2}));
      break;
    default:
      throw Not_implemented("build_binary_smt: "s + inst->name());
    }
}

void Converter::build_ternary_smt(const Inst *inst)
{
  assert(inst->nof_args == 3);
  switch (inst->op)
    {
    case Op::ARRAY_SET_FLAG:
      {
	Term arg1 = inst_as_array(inst->args[0]);
	Term arg2 = inst_as_bv(inst->args[1]);
	Term arg3 = inst_as_bool(inst->args[2]);
	Term array = tm.mk_term(Kind::ARRAY_STORE, {arg1, arg2, arg3});
	inst2array.emplace(inst, array);
      }
      break;
    case Op::ARRAY_SET_SIZE:
    case Op::ARRAY_SET_INDEF:
    case Op::ARRAY_STORE:
      {
	Term arg1 = inst_as_array(inst->args[0]);
	Term arg2 = inst_as_bv(inst->args[1]);
	Term arg3 = inst_as_bv(inst->args[2]);
	Term array = tm.mk_term(Kind::ARRAY_STORE, {arg1, arg2, arg3});
	inst2array.emplace(inst, array);
      }
      break;
    case Op::EXTRACT:
      {
	Term arg = inst_as_bv(inst->args[0]);
	uint32_t high = inst->args[1]->value();
	uint32_t low = inst->args[2]->value();
	Term res = tm.mk_term(Kind::BV_EXTRACT, {arg}, {high, low});
	inst2bv.emplace(inst, res);
      }
      break;
    case Op::ITE:
      if (inst2array.contains(inst->args[1]))
	{
	  Term arg1 = inst_as_bool(inst->args[0]);
	  Term arg2 = inst_as_array(inst->args[1]);
	  Term arg3 = inst_as_array(inst->args[2]);
	  inst2array.emplace(inst, ite(arg1, arg2, arg3));
	}
      else if (inst->bitsize == 1
	       && inst2bool.contains(inst->args[1])
	       && inst2bool.contains(inst->args[2]))
	{
	  Term arg1 = inst_as_bool(inst->args[0]);
	  Term arg2 = inst_as_bool(inst->args[1]);
	  Term arg3 = inst_as_bool(inst->args[2]);
	  inst2bool.emplace(inst, ite(arg1, arg2, arg3));
	}
      else
	{
	  Term arg1 = inst_as_bool(inst->args[0]);
	  Term arg2 = inst_as_bv(inst->args[1]);
	  Term arg3 = inst_as_bv(inst->args[2]);
	  inst2bv.emplace(inst, ite(arg1, arg2, arg3));
	}
      break;
    case Op::ITE_UB:
      {
	assert(is_value_zero(inst->args[2]));
	Term arg1 = inst_as_bool(inst->args[0]);
	Term arg2 = inst_as_bool(inst->args[1]);
	inst2bool.emplace(inst, tm.mk_term(Kind::AND, {arg1, arg2}));
	break;
      }
    default:
      throw Not_implemented("build_ternary_smt: "s + inst->name());
    }
}

void Converter::build_conversion_smt(const Inst *inst)
{
  switch (inst->op)
    {
    case Op::SEXT:
      {
	Term arg = inst_as_bv(inst->args[0]);
	assert(inst->args[0]->bitsize < inst->bitsize);
	unsigned bits =  inst->bitsize - inst->args[0]->bitsize;
	if (inst->args[0]->bitsize == 1 && inst->bitsize <= 128)
	  {
	    Sort b1_sort = tm.mk_bv_sort(1);
	    Term arg = inst_as_bool(inst->args[0]);
	    Term zero = tm.mk_bv_value_uint64(b1_sort, 0);
	    zero = tm.mk_term(Kind::BV_ZERO_EXTEND, {zero}, {bits});
	    zero = solver.simplify(zero);
	    Term m1 = tm.mk_bv_value_uint64(b1_sort, 1);
	    m1 = tm.mk_term(Kind::BV_SIGN_EXTEND, {m1}, {bits});
	    m1 = solver.simplify(m1);
	    inst2bv.emplace(inst, ite(arg, m1, zero));
	  }
	else
	  {
	    Term res = tm.mk_term(Kind::BV_SIGN_EXTEND, {arg}, {bits});
	    inst2bv.emplace(inst, res);
	  }
      }
      break;
    case Op::ZEXT:
      {
	Term arg = inst_as_bv(inst->args[0]);
	assert(inst->args[0]->bitsize < inst->bitsize);
	unsigned bits =  inst->bitsize - inst->args[0]->bitsize;
	if (inst->args[0]->bitsize == 1 && inst->bitsize <= 128)
	  {
	    Sort b1_sort = tm.mk_bv_sort(1);
	    Term arg = inst_as_bool(inst->args[0]);
	    Term zero = tm.mk_bv_value_uint64(b1_sort, 0);
	    zero = tm.mk_term(Kind::BV_ZERO_EXTEND, {zero}, {bits});
	    zero = solver.simplify(zero);
	    Term one = tm.mk_bv_value_uint64(b1_sort, 1);
	    one = tm.mk_term(Kind::BV_ZERO_EXTEND, {one}, {bits});
	    one = solver.simplify(one);
	    inst2bv.emplace(inst, ite(arg, one, zero));
	  }
	else
	  {
	    Term res = tm.mk_term(Kind::BV_ZERO_EXTEND, {arg}, {bits});
	    inst2bv.emplace(inst, res);
	  }
      }
      break;
    case Op::F2U:
      {
	Term arg = inst_as_fp(inst->args[0]);
	Term res = tm.mk_term(Kind::FP_TO_UBV, {rm_rtz, arg}, {inst->bitsize});
	inst2bv.emplace(inst, res);
      }
      break;
    case Op::F2S:
      {
	Term arg = inst_as_fp(inst->args[0]);
	Term res = tm.mk_term(Kind::FP_TO_SBV, {rm_rtz, arg}, {inst->bitsize});
	inst2bv.emplace(inst, res);
      }
      break;
    case Op::S2F:
      {
	Term arg = inst_as_bv(inst->args[0]);
	auto [exp_size, sig_size] = fp_exp_sig_size(inst->bitsize);
	Term res = tm.mk_term(Kind::FP_TO_FP_FROM_SBV, {rm_rne, arg},
			      {exp_size, sig_size});
	inst2fp.emplace(inst, res);
      }
      break;
    case Op::U2F:
      {
	Term arg = inst_as_bv(inst->args[0]);
	auto [exp_size, sig_size] = fp_exp_sig_size(inst->bitsize);
	Term res = tm.mk_term(Kind::FP_TO_FP_FROM_UBV, {rm_rne, arg},
			      {exp_size, sig_size});
	inst2fp.emplace(inst, res);
      }
      break;
    case Op::FCHPREC:
      {
	Term arg = inst_as_fp(inst->args[0]);
	auto [exp_size, sig_size] = fp_exp_sig_size(inst->bitsize);
	Term res = tm.mk_term(Kind::FP_TO_FP_FROM_FP, {rm_rne, arg},
			      {exp_size, sig_size});
	inst2fp.emplace(inst, res);
      }
      break;
    default:
      throw Not_implemented("build_conversion_smt: "s + inst->name());
    }
}

void Converter::build_solver_smt(const Inst *inst)
{
  if (inst->nof_args == 1)
    {
      switch (inst->op)
	{
	default:
	  throw Not_implemented("build_solver_smt: "s + inst->name());
	}
    }
  else if (inst->nof_args == 2)
    {
      switch (inst->op)
	{
	case Op::PARAM:
	  {
	    uint32_t index = inst->args[0]->value();
	    char name[100];
	    sprintf(name, ".param%" PRIu32, index);
	    Sort sort = tm.mk_bv_sort(inst->bitsize);
	    Term param = tm.mk_const(sort, name);
	    input.push_back(param);
	    inst2bv.emplace(inst, param);
	  }
	  break;
	case Op::PRINT:
	  {
	    Term arg1 = inst_as_bv(inst->args[0]);
	    Term arg2 = inst_as_bv(inst->args[1]);
	    print.emplace_back(arg1, arg2);
	  }
	  break;
	case Op::SRC_ABORT:
	  assert(!src.abort);
	  assert(!src.abort_san);
	  src.abort = inst->args[0];
	  src.abort_san = inst->args[1];
	  return;
	case Op::SRC_EXIT:
	  assert(!src.exit);
	  assert(!src.exit_val);
	  src.exit = inst->args[0];
	  src.exit_val = inst->args[1];
	  return;
	case Op::SRC_RETVAL:
	  assert(!src.retval);
	  assert(!src.retval_indef);
	  src.retval = inst->args[0];
	  src.retval_indef = inst->args[1];
	  return;
	case Op::SRC_UB:
	  assert(!src.unique_ub && !src.common_ub);
	  src.common_ub = inst->args[0];
	  src.unique_ub = inst->args[1];
	  return;
	case Op::SYMBOLIC:
	  {
	    uint32_t index = inst->args[0]->value();
	    char name[100];
	    sprintf(name, ".symbolic%" PRIu32, index);
	    Sort sort = tm.mk_bv_sort(inst->bitsize);
	    Term symbolic = tm.mk_const(sort, name);
	    inst2bv.emplace(inst, symbolic);
	  }
	  break;
	case Op::TGT_ABORT:
	  assert(!tgt.abort);
	  assert(!tgt.abort_san);
	  tgt.abort = inst->args[0];
	  tgt.abort_san = inst->args[1];
	  return;
	case Op::TGT_EXIT:
	  assert(!tgt.exit);
	  assert(!tgt.exit_val);
	  tgt.exit = inst->args[0];
	  tgt.exit_val = inst->args[1];
	  return;
	case Op::TGT_RETVAL:
	  assert(!tgt.retval);
	  assert(!tgt.retval_indef);
	  tgt.retval = inst->args[0];
	  tgt.retval_indef = inst->args[1];
	  return;
	case Op::TGT_UB:
	  assert(!tgt.unique_ub && !tgt.common_ub);
	  tgt.common_ub = inst->args[0];
	  tgt.unique_ub = inst->args[1];
	  return;
	case Op::VER_ABORT:
	  assert(!ver.abort);
	  assert(!ver.abort_san);
	  ver.abort = inst->args[0];
	  ver.abort_san = inst->args[1];
	  return;
	case Op::VER_UB:
	  assert(!ver.ub_assume && !ver.ub);
	  ver.ub_assume = inst->args[0];
	  ver.ub = inst->args[1];
	  return;
	default:
	  throw Not_implemented("build_solver_smt: "s + inst->name());
	}
    }
  else if (inst->nof_args == 3)
    {
      switch (inst->op)
	{
	case Op::SRC_MEM:
	  assert(!src.memory);
	  assert(!src.memory_size);
	  src.memory = inst->args[0];
	  src.memory_size = inst->args[1];
	  src.memory_indef = inst->args[2];
	  return;
	case Op::TGT_MEM:
	  assert(!tgt.memory);
	  assert(!tgt.memory_size);
	  tgt.memory = inst->args[0];
	  tgt.memory_size = inst->args[1];
	  tgt.memory_indef = inst->args[2];
	  return;
	default:
	  throw Not_implemented("build_solver_smt: "s + inst->name());
	}
    }
  else
    throw Not_implemented("build_solver_smt: "s + inst->name());
}

void Converter::build_special_smt(const Inst *inst)
{
  switch (inst->op)
    {
    case Op::RET:
      assert(inst->nof_args == 0);
      break;
    case Op::VALUE:
      {
	uint64_t low = inst->value();
	uint64_t high = inst->value() >> 64;
	if (inst->bitsize > 64)
	  {
	    Sort lo_sort = tm.mk_bv_sort(64);
	    Term lo = tm.mk_bv_value_uint64(lo_sort, low);
	    Sort hi_sort = tm.mk_bv_sort(inst->bitsize - 64);
	    Term hi = tm.mk_bv_value_uint64(hi_sort, high);
	    Term concat = tm.mk_term(Kind::BV_CONCAT, {hi, lo});
	    inst2bv.emplace(inst, solver.simplify(concat));
	  }
	else
	  {
	    Sort lo_sort = tm.mk_bv_sort(inst->bitsize);
	    inst2bv.emplace(inst, tm.mk_bv_value_uint64(lo_sort, low));
	  }
	if (inst->bitsize == 1)
	  {
	    if (low)
	      inst2bool.emplace(inst, tm.mk_true());
	    else
	      inst2bool.emplace(inst, tm.mk_false());
	  }
      }
      break;
    default:
      throw Not_implemented("build_special_smt: "s + inst->name());
    }
}

void Converter::build_smt(const Inst *inst)
{
  switch (inst->iclass())
    {
    case Inst_class::icomparison:
      build_bv_comparison_smt(inst);
      break;
    case Inst_class::fcomparison:
      build_fp_comparison_smt(inst);
      break;
    case Inst_class::mem_nullary:
      build_memory_state_smt(inst);
      break;
    case Inst_class::iunary:
      build_bv_unary_smt(inst);
      break;
    case Inst_class::funary:
      build_fp_unary_smt(inst);
      break;
    case Inst_class::ibinary:
      build_bv_binary_smt(inst);
      break;
    case Inst_class::fbinary:
      build_fp_binary_smt(inst);
      break;
    case Inst_class::ternary:
      build_ternary_smt(inst);
      break;
    case Inst_class::conv:
      build_conversion_smt(inst);
      break;
    case Inst_class::solver_unary:
    case Inst_class::solver_binary:
    case Inst_class::solver_ternary:
      build_solver_smt(inst);
      break;
    case Inst_class::special:
      build_special_smt(inst);
      break;
    default:
      throw Not_implemented("build_smt: "s + inst->name());
    }
}

void Converter::convert_function()
{
  for (auto bb : func->bbs)
    {
      assert(bb->phis.empty());
      for (Inst *inst = bb->first_inst; inst; inst = inst->next)
	{
	  build_smt(inst);
	}
    }

  // If both src and tgt retval_indef is 0, then it is the same as no
  // retval_indef.
  if (src.retval_indef
      && src.retval_indef == tgt.retval_indef
      && is_zero(src.retval_indef))
    {
      src.retval_indef = nullptr;
      tgt.retval_indef = nullptr;
    }

  Basic_block *bb = func->bbs[0];
  if (!src.abort && tgt.abort)
    src.abort = bb->value_inst(0, 1);
  if (!tgt.abort && src.abort)
    tgt.abort = bb->value_inst(0, 1);
  if (!src.exit && tgt.exit)
    {
      src.exit = bb->value_inst(0, 1);
      src.exit_val = bb->value_inst(0, tgt.exit_val->bitsize);
    }
  if (!tgt.exit && src.exit)
    {
      tgt.exit = bb->value_inst(0, 1);
      tgt.exit_val = bb->value_inst(0, src.exit_val->bitsize);
    }
}

std::string value_string(const Term& val)
{
  return "0x" + val.value<std::string>(16);
}

Solver_result run_solver(Bitwuzla& solver, const char *str, Converter& conv)
{
  if (config.verbose > 2)
    {
      fprintf(stderr, "SMTGCC: SMTLIB2 for %s:\n", str);
      solver.print_formula(std::cerr);
    }
  Result result;
  try
    {
      result = solver.check_sat();
    }
  catch (const std::bad_alloc& e)
    {
      throw Error("Bitwuzla out of memory");
    }
  if (result == Result::UNSAT)
    {
      return {Result_status::correct, {}};
    }
  else if (result == Result::SAT)
    {
      std::string msg = "Transformation is not correct ("s + str + ")\n";
      for (auto& term : conv.input)
	{
	  std::string name;
	  auto symbol_name = term.symbol();
	  if (symbol_name)
	    name = *symbol_name;
	  else
	    name = "???";
	  Term value = solver.get_value(term);
	  msg = msg + name + " = " + value_string(value) + "\n";
	}
      for (auto& [term1, term2] : conv.print)
	{
	  Term value1 = solver.get_value(term1);
	  Term value2 = solver.get_value(term2);
	  msg = msg + "print " + value_string(value1) + ", ";
	  msg = msg + value_string(value2) + "\n";
	}
      return {Result_status::incorrect, msg};
    }
  else if (result == Result::UNKNOWN)
    {
      std::string msg = "Analysis timed out ("s + str + ")\n";
      return {Result_status::unknown, msg};
    }

  throw Not_implemented("run_solver: unknown solver.check_sat return");
}

void set_bitwuzla_limits(Options& options)
{
  options.set(Option::PRODUCE_MODELS, true);
  options.set(Option::TIME_LIMIT_PER, config.timeout);
  options.set(Option::MEMORY_LIMIT, config.memory_limit);
}

Term abort_differ(TermManager& tm, Converter& conv)
{
  if (!conv.src.abort)
    {
      assert(!conv.tgt.abort);
      return tm.mk_false();
    }

  Term src_abort_term = conv.inst_as_bool(conv.src.abort);
  Term tgt_abort_term = conv.inst_as_bool(conv.tgt.abort);
  return tm.mk_term(Kind::XOR, {src_abort_term, tgt_abort_term});
}

Term exit_differ(TermManager& tm, Converter& conv)
{
  if (!conv.src.exit)
    {
      assert(!conv.tgt.exit);
      return tm.mk_false();
    }

  Term src_exit_term = conv.inst_as_bool(conv.src.exit);
  Term tgt_exit_term = conv.inst_as_bool(conv.tgt.exit);
  Term exit_differ = tm.mk_term(Kind::XOR, {src_exit_term, tgt_exit_term});
  Term src_exit_val_term = conv.inst_as_bv(conv.src.exit_val);
  Term tgt_exit_val_term = conv.inst_as_bv(conv.tgt.exit_val);
  Term exit_val_differ =
    tm.mk_term(Kind::DISTINCT, {src_exit_val_term, tgt_exit_val_term});
  exit_val_differ = tm.mk_term(Kind::AND, {src_exit_term, exit_val_differ});
  return tm.mk_term(Kind::OR, {exit_differ, exit_val_differ});
}

void setup_solver(Bitwuzla& solver, Converter& conv, Term& not_src_common_ub_term, Term& not_src_unique_ub_term)
{
  solver.assert_formula(not_src_common_ub_term);
  solver.assert_formula(not_src_unique_ub_term);
  for (auto& fp_constraint : conv.fp_constraints)
    solver.assert_formula(fp_constraint);
}

} // end anonymous namespace

std::pair<SStats, Solver_result> check_refine_bitwuzla(Function *func)
{
  assert(func->bbs.size() == 1);

  TermManager tm;
  Options options;
  set_bitwuzla_limits(options);

  // Solver used by the Converter to simplify constant expressions.
  Bitwuzla conv_solver(tm, options);

  SStats stats;
  stats.skipped = false;

  Converter conv(tm, conv_solver, func);
  Term src_common_ub_term = conv.inst_as_bool(conv.src.common_ub);
  Term src_unique_ub_term = conv.inst_as_bool(conv.src.unique_ub);
  Term not_src_common_ub_term = tm.mk_term(Kind::NOT, {src_common_ub_term});
  Term not_src_unique_ub_term = tm.mk_term(Kind::NOT, {src_unique_ub_term});
  Term tgt_unique_ub_term = conv.inst_as_bool(conv.tgt.unique_ub);

  // Ensure the returned value exists as a bit vector. We must do this
  // before adding the assert_formula so that it gets all the floating-point
  // constraints if the return value is floating-point.
  if (conv.src.retval)
    {
      conv.inst_as_bv(conv.src.retval);
      conv.inst_as_bv(conv.tgt.retval);
    }

  std::string warning;

  // Check that the function calls abort/exit identically for src and tgt.
  if (need_checking_abort(conv.src, conv.tgt))
    {
      Bitwuzla solver(tm, options);
      setup_solver(solver, conv,
		   not_src_common_ub_term, not_src_unique_ub_term);
      Term differ =
	tm.mk_term(Kind::OR, {abort_differ(tm, conv), exit_differ(tm, conv)});
      solver.assert_formula(differ);
      uint64_t start_time = get_time();
      Solver_result solver_result = run_solver(solver, "abort/exit", conv);
      stats.time[0] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	{
	  assert(solver_result.message);
	  std::string msg = *solver_result.message;
	  Term tgt_ub_val = solver.get_value(tgt_unique_ub_term);
	  msg = msg + "tgt ub: " + tgt_ub_val.value<std::string>() + "\n";
	  Solver_result result = {Result_status::incorrect, msg};
	  return std::pair<SStats, Solver_result>(stats, result);
	}
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  // Check that the returned value (if any) is the same for src and tgt.
  if (need_checking_retval(conv.src, conv.tgt))
    {
      Bitwuzla solver(tm, options);
      setup_solver(solver, conv,
		   not_src_common_ub_term, not_src_unique_ub_term);
      Term src_term = conv.inst_as_bv(conv.src.retval);
      Term tgt_term = conv.inst_as_bv(conv.tgt.retval);

      Term is_more_indef = tm.mk_false();
      if (conv.src.retval_indef)
	{
	  Term src_indef = conv.inst_as_bv(conv.src.retval_indef);
	  Term src_mask = tm.mk_term(Kind::BV_NOT, {src_indef});
	  src_term = tm.mk_term(Kind::BV_AND, {src_term, src_mask});
	  tgt_term = tm.mk_term(Kind::BV_AND, {tgt_term, src_mask});

	  // Check that tgt is not more indef than src.
	  if (conv.tgt.retval_indef != conv.src.retval_indef)
	    {
	      Term tgt_indef = conv.inst_as_bv(conv.tgt.retval_indef);
	      Term indef_result =
		tm.mk_term(Kind::BV_AND, {tgt_indef, src_mask});
	      Term zero =
		tm.mk_bv_zero(tm.mk_bv_sort(conv.tgt.retval->bitsize));
	      is_more_indef = tm.mk_term(Kind::DISTINCT, {indef_result, zero});
	    }
	}

      if (conv.src.abort)
	{
	  Term aborted_term = conv.inst_as_bool(conv.src.abort);
	  Term not_aborted =
	    tm.mk_term(Kind::NOT, {conv.inst_as_bool(conv.src.abort)});
	  solver.assert_formula(not_aborted);
	}
      if (conv.src.exit)
	{
	  Term exited_term = conv.inst_as_bool(conv.src.exit);
	  Term not_exited =
	    tm.mk_term(Kind::NOT, {conv.inst_as_bool(conv.src.exit)});
	  solver.assert_formula(not_exited);
	}
      Term res1 = tm.mk_term(Kind::DISTINCT, {src_term, tgt_term});
      Term res2 = tm.mk_term(Kind::OR, {res1, is_more_indef});
      solver.assert_formula(res2);
      uint64_t start_time = get_time();
      Solver_result solver_result = run_solver(solver, "retval", conv);
      stats.time[1] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	{
	  assert(solver_result.message);
	  Term src_val = solver.get_value(src_term);
	  Term tgt_val = solver.get_value(tgt_term);
	  std::string msg = *solver_result.message;
	  msg = msg + "src retval: " + value_string(src_val) + "\n";
	  msg = msg + "tgt retval: " + value_string(tgt_val) + "\n";
	  if (conv.src.retval_indef)
	    {
	      Term src_indef = conv.inst_as_bv(conv.src.retval_indef);
	      Term tgt_indef = conv.inst_as_bv(conv.tgt.retval_indef);
	      Term src_indef_val = solver.get_value(src_indef);
	      Term tgt_indef_val = solver.get_value(tgt_indef);
	      msg = msg + "src indef: " + value_string(src_indef_val) + "\n";
	      msg = msg + "tgt indef: " + value_string(tgt_indef_val) + "\n";
	    }
	  Term tgt_ub_val = solver.get_value(tgt_unique_ub_term);
	  msg = msg + "tgt ub: " + tgt_ub_val.value<std::string>() + "\n";
	  Solver_result result = {Result_status::incorrect, msg};
	  return std::pair<SStats, Solver_result>(stats, result);
	}
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  // Check that the global memory is consistent for src and tgt.
  if (need_checking_memory(conv.src, conv.tgt))
    {
      Bitwuzla solver(tm, options);
      setup_solver(solver, conv,
		   not_src_common_ub_term, not_src_unique_ub_term);
      Term src_mem = conv.inst_as_array(conv.src.memory);
      Term src_mem_size = conv.inst_as_array(conv.src.memory_size);
      Term src_mem_indef = conv.inst_as_array(conv.src.memory_indef);

      Term tgt_mem = conv.inst_as_array(conv.tgt.memory);
      Term tgt_mem_indef = conv.inst_as_array(conv.tgt.memory_indef);

      Sort ptr_sort = tm.mk_bv_sort(func->module->ptr_bits);
      Term ptr = tm.mk_const(ptr_sort, ".ptr");
      uint32_t ptr_id_high = func->module->ptr_id_high;
      uint32_t ptr_id_low = func->module->ptr_id_low;
      Term id = tm.mk_term(Kind::BV_EXTRACT, {ptr}, {ptr_id_high, ptr_id_low});
      uint32_t ptr_offset_high = func->module->ptr_offset_high;
      uint32_t ptr_offset_low = func->module->ptr_offset_low;
      Term offset =
	tm.mk_term(Kind::BV_EXTRACT, {ptr}, {ptr_offset_high, ptr_offset_low});

      // Only check global memory.
      Term zero_id = tm.mk_bv_zero(tm.mk_bv_sort(func->module->ptr_id_bits));
      Term cond1 = tm.mk_term(Kind::BV_SGT, {id, zero_id});
      solver.assert_formula(cond1);

      // Only check memory within a memory block.
      Term mem_size = tm.mk_term(Kind::ARRAY_SELECT, {src_mem_size, id});
      Term cond2 = tm.mk_term(Kind::BV_ULT, {offset, mem_size});
      solver.assert_formula(cond2);

      // Check that src and tgt are the same for the bits where src is defined
      // and that tgt is not more indefinite than src.
      Term zero_byte = tm.mk_bv_zero(tm.mk_bv_sort(8));
      Term src_byte = tm.mk_term(Kind::ARRAY_SELECT, {src_mem, ptr});
      Term tgt_byte = tm.mk_term(Kind::ARRAY_SELECT, {tgt_mem, ptr});
      Term src_indef = zero_byte;
      Term tgt_indef = zero_byte;
      if (conv.src.memory_indef->op != Op::MEM_INDEF_ARRAY
	  || conv.tgt.memory_indef->op != Op::MEM_INDEF_ARRAY)
	{
	  Term src_mask = tm.mk_bv_value_uint64(tm.mk_bv_sort(8), 255);
	  tgt_indef = tm.mk_term(Kind::ARRAY_SELECT, {tgt_mem_indef, ptr});
	  if (conv.src.memory_indef->op != Op::MEM_INDEF_ARRAY)
	    {
	      src_indef = tm.mk_term(Kind::ARRAY_SELECT, {src_mem_indef, ptr});
	      src_mask = tm.mk_term(Kind::BV_NOT, {src_indef});
	      src_byte = tm.mk_term(Kind::BV_AND, {src_byte, src_mask});
	      tgt_byte = tm.mk_term(Kind::BV_AND, {tgt_byte, src_mask});
	    }
	  Term cond3 = tm.mk_term(Kind::DISTINCT, {src_byte, tgt_byte});
	  if (conv.tgt.memory_indef->op != Op::MEM_INDEF_ARRAY)
	    {
	      if (conv.src.memory_indef->op != Op::MEM_INDEF_ARRAY)
		tgt_indef = tm.mk_term(Kind::BV_AND, {tgt_indef, src_mask});
	      Term cond4 = tm.mk_term(Kind::DISTINCT, {tgt_indef, zero_byte});
	      cond3 = tm.mk_term(Kind::OR, {cond3, cond4});
	    }
	  solver.assert_formula(cond3);
	}
      else
	{
	  Term cond3 = tm.mk_term(Kind::DISTINCT, {src_byte, tgt_byte});
	  solver.assert_formula(cond3);
	}

      uint64_t start_time = get_time();
      Solver_result solver_result = run_solver(solver, "Memory", conv);
      stats.time[2] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	{
	  assert(solver_result.message);
	  Term ptr_val = solver.get_value(ptr);
	  Term src_byte_val = solver.get_value(src_byte);
	  Term tgt_byte_val = solver.get_value(tgt_byte);
	  Term src_indef_val = solver.get_value(src_indef);
	  Term tgt_indef_val = solver.get_value(tgt_indef);
	  std::string msg = *solver_result.message;
	  msg = msg + "\n.ptr = " + value_string(ptr_val) + "\n";
	  msg = msg + "src *.ptr: " + value_string(src_byte_val) + "\n";
	  msg = msg + "tgt *.ptr: " + value_string(tgt_byte_val) + "\n";
	  msg = msg + "src indef: " + value_string(src_indef_val) + "\n";
	  msg = msg + "tgt indef: " + value_string(tgt_indef_val) + "\n";
	  Term tgt_ub_val = solver.get_value(tgt_unique_ub_term);
	  msg = msg + "tgt ub: " + tgt_ub_val.value<std::string>() + "\n";
	  Solver_result result = {Result_status::incorrect, msg};
	  return std::pair<SStats, Solver_result>(stats, result);
	}
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  // Check that tgt does not have UB that is not in src.
  if (need_checking_ub(conv.src, conv.tgt))
    {
      Bitwuzla solver(tm, options);
      setup_solver(solver, conv,
		   not_src_common_ub_term, not_src_unique_ub_term);
      solver.assert_formula(tgt_unique_ub_term);
      uint64_t start_time = get_time();
      Solver_result solver_result = run_solver(solver, "UB", conv);
      stats.time[3] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	return std::pair<SStats, Solver_result>(stats, solver_result);
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  if (!warning.empty())
    {
      Solver_result result = {Result_status::unknown, warning};
      return std::pair<SStats, Solver_result>(stats, result);
    }
  return std::pair<SStats, Solver_result>(stats, {Result_status::correct, {}});
}

std::pair<SStats, Solver_result> verify_bitwuzla(Function *func)
{
  assert(func->bbs.size() == 1);

  TermManager tm;
  Options options;
  set_bitwuzla_limits(options);

  // Solver used by the Converter to simplify constant expressions.
  Bitwuzla conv_solver(tm, options);

  SStats stats;
  stats.skipped = false;

  Converter conv(tm, conv_solver, func);
  Term ub_assume_term = conv.inst_as_bool(conv.ver.ub_assume);
  Term ub_term = conv.inst_as_bool(conv.ver.ub);
  Term not_ub_assume_term = tm.mk_term(Kind::NOT, {ub_assume_term});

  std::string warning;

  // Check if the function may invoke undefined behavior.
  if (need_verifying_ub(conv.ver))
    {
      Bitwuzla solver(tm, options);
      solver.assert_formula(not_ub_assume_term);
      for (auto& fp_constraint : conv.fp_constraints)
	solver.assert_formula(fp_constraint);

      solver.assert_formula(ub_term);
      uint64_t start_time = get_time();
      Solver_result solver_result =
	run_solver(solver, "Function invokes undefined behavior", conv);
      stats.time[3] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	return std::pair<SStats, Solver_result>(stats, solver_result);
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  // Check if the function may call abort.
  if (need_verifying_abort(conv.ver))
    {
      Bitwuzla solver(tm, options);
      solver.assert_formula(not_ub_assume_term);
      for (auto& fp_constraint : conv.fp_constraints)
	solver.assert_formula(fp_constraint);

      solver.assert_formula(conv.inst_as_bool(conv.ver.abort));
      uint64_t start_time = get_time();
      Solver_result solver_result =
	run_solver(solver, "Function calls abort", conv);
      stats.time[0] = std::max(get_time() - start_time, (uint64_t)1);
      if (solver_result.status == Result_status::incorrect)
	return std::pair<SStats, Solver_result>(stats, solver_result);
      if (solver_result.status == Result_status::unknown)
	{
	  assert(solver_result.message);
	  warning = warning + *solver_result.message;
	}
    }

  if (!warning.empty())
    {
      Solver_result result = {Result_status::unknown, warning};
      return std::pair<SStats, Solver_result>(stats, result);
    }
  return std::pair<SStats, Solver_result>(stats, {Result_status::correct, {}});
}

} // end namespace smtgcc

#else

#include "smtgcc.h"

namespace smtgcc {

std::pair<SStats, Solver_result> check_refine_bitwuzla(Function *)
{
  throw Not_implemented("bitwuzla is not available");
}

std::pair<SStats, Solver_result> verify_bitwuzla(Function *)
{
  throw Not_implemented("bitwuzla is not available");
}

} // end namespace smtgcc

#endif

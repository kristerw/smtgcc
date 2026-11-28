// Functionality for performing the check. The code converts the IR to a
// simplified form and sends it to the SMT solver.
// The simplification consists of:
//  * Removing all control flow
//    - Including changing LOAD/STORE/etc. to ARRAY_LOAD/ARRAY_STORE/etc.
//      that takes the memory state as an input parameter.
//  * For check_refine, it combines the two functions into one (where
//    the values to check are indicated by special instructions, such
//    as SRC_RETVAL and TGT_RETVAL.
//  * Running CSE. This helps the SMT solver, as many GCC optimizations
//    only makes minor changes to the IR, so most of the code is identical
//    for src and tgt.
#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include "smtgcc.h"

using namespace std::string_literals;
namespace smtgcc {
namespace {

struct Cse_key
{
  Op op;
  Inst *arg1 = nullptr;
  Inst *arg2 = nullptr;
  Inst *arg3 = nullptr;

  Cse_key(Op op)
    : op{op}
  {}
  Cse_key(Op op, Inst *arg1)
    : op{op}
    , arg1{arg1}
  {}
  Cse_key(Op op, Inst *arg1, Inst *arg2)
    : op{op}
    , arg1{arg1}
    , arg2{arg2}
  {}
  Cse_key(Op op, Inst *arg1, Inst *arg2, Inst *arg3)
    : op{op}
    , arg1{arg1}
    , arg2{arg2}
    , arg3{arg3}
  {}

  friend bool operator<(const Cse_key& lhs, const Cse_key& rhs)
  {
    if (lhs.op < rhs.op) return true;
    if (lhs.op > rhs.op) return false;

    if (lhs.arg1 < rhs.arg1) return true;
    if (lhs.arg1 > rhs.arg1) return false;

    if (lhs.arg2 < rhs.arg2) return true;
    if (lhs.arg2 > rhs.arg2) return false;

    return lhs.arg3 < rhs.arg3;
  }

  bool operator==(const Cse_key &other) const
  {
    return op == other.op
      && arg1 == other.arg1
      && arg2 == other.arg2
      && arg3 == other.arg3;
  }
};

struct Cse_key_hash {
  std::size_t operator()(const Cse_key& key) const
  {
    size_t h = (size_t)key.op;
    h ^= 0x9e3779b9 + (h << 6) + (h >> 2) + (size_t)key.arg1;
    h ^= 0x9e3779b9 + (h << 6) + (h >> 2) + (size_t)key.arg2;
    h ^= 0x9e3779b9 + (h << 6) + (h >> 2) + (size_t)key.arg3;
    return h;
  }
};

// Comparison function for instructions.
//
// This is mostly used for sets etc. where we need a consistent order.
// But for Op::ADD canonicalization we have higher requirements: We want
// the instructions in the order they are created, but with Op::VALUE
// instructions placed after non-Op::VALUE instructions so that we can
// constant fold the constants without affecting the rest of the sequence.
struct Inst_comp {
  bool operator()(const Inst *a, const Inst *b) const {
    return a->id < b->id;
  }
};
struct Inst_comp_add {
  bool operator()(const Inst *a, const Inst *b) const {
    if (a->op == Op::VALUE && b->op != Op::VALUE)
      return false;
    else if (a->op != Op::VALUE && b->op == Op::VALUE)
      return true;
    else
      return a->id < b->id;
  }
};

struct Cse {
private:
  std::unordered_map<Cse_key, Inst *, Cse_key_hash> key2inst;

  Inst *get_inst(const Cse_key& key);
  bool is_min_max(Inst *arg1, Inst *arg2, Inst *arg3);
  Inst *cse_min_max(Inst *arg1, Inst *arg2, Inst *arg3);

public:
  Inst *get_inst(Op op)
  {
    const Cse_key key(op);
    return get_inst(key);
  }
  Inst *get_inst(Op op, Inst *arg1, bool check_neg_ite = true)
  {
    if (op == Op::NOT && arg1->op == Op::NOT)
      return arg1->args[0];
    const Cse_key key(op, arg1);
    Inst *inst = get_inst(key);
    if (!inst && op == Op::NOT && arg1->op == Op::ITE && check_neg_ite)
      {
	if (Inst *a2 = get_inst(Op::NOT, arg1->args[1], false))
	  {
	    if (Inst *a3 = get_inst(Op::NOT, arg1->args[2], false))
	      return get_inst(Op::ITE, arg1->args[0], a2, a3);
	  }
      }
    return inst;
  }
  Inst *get_inst(Op op, Inst *arg1, Inst *arg2)
  {
    const Cse_key key(op, arg1, arg2);
    Inst *inst = get_inst(key);
    return inst;
  }
  Inst *get_inst(Op op, Inst *arg1, Inst *arg2, Inst *arg3)
  {
    const Cse_key key(op, arg1, arg2, arg3);
    Inst *inst = get_inst(key);
    if (!inst && op == Op::ITE && is_min_max(arg1, arg2, arg3))
      inst = cse_min_max(arg1, arg2, arg3);
    return inst;
  }
  void set_inst(Inst *inst, Op op)
  {
    const Cse_key key(op);
    key2inst.insert({key, inst});
  }
  void set_inst(Inst *inst, Op op, Inst *arg1)
  {
    const Cse_key key(op, arg1);
    key2inst.insert({key, inst});
  }
  void set_inst(Inst *inst, Op op, Inst *arg1, Inst *arg2)
  {
    const Cse_key key(op, arg1, arg2);
    key2inst.insert({key, inst});
  }
  void set_inst(Inst *inst, Op op, Inst *arg1, Inst *arg2, Inst *arg3)
  {
    const Cse_key key(op, arg1, arg2, arg3);
    key2inst.insert({key, inst});
  }
  void clear()
  {
    key2inst.clear();
  }
};

struct Mem_state
{
  Inst *size;
  Inst *mem;
  Inst *indef;
  Inst *indef_as1;
  Inst *flag;
  Inst *flag_as1;
};

// Convert the IR of a function to a form having essentially 1-1
// correspondence to what the SMT solver is using. In particular
// eliminate control flow, and change the memory operations to use
// arrays.
class Converter : Simplify_config {
  // True if simplify_inst should be called while building instructions.
  bool run_simplify_inst;

  // True if we are currently canonicalizing Op::ADD sequences. Used to
  // prevent recursive calls while building the canonicalized sequence.
  bool processing_canonicalization = false;

  // Caches of canonicalized Op::AND and Op::OR instructions.
  std::unordered_map<Inst *, Inst *> canonicalized_and;
  std::unordered_map<Inst *, Inst *> canonicalized_or;

  // Maps basic blocks to an expression telling if it is executed.
  std::map<Basic_block *, Inst *> bb2cond;

  // Maps a basic block to the set of expressions determining if it
  // contains UB.
  std::map<Basic_block *, std::vector<Inst *>> bb2ub;
  std::map<Basic_block *, std::vector<Inst *>> bb2ub_assume;

  // Maps the path condition for a basic block to the set of expressions
  // determining if it contains UB.
  std::map<Inst *, std::vector<Inst *>, Inst_comp> src_bbcond2ub;
  std::map<Inst *, std::vector<Inst *>, Inst_comp> tgt_bbcond2ub;
  std::map<Inst *, std::vector<Inst *>, Inst_comp> ver_bbcond2ub;
  std::map<Inst *, std::vector<Inst *>, Inst_comp> ver_bbcond2ub_assume;

  // Maps basic blocks to the memory state at the end of the basic block.
  std::map<Basic_block *, Inst *> bb2memory;
  std::map<Basic_block *, Inst *> bb2memory_size;
  std::map<Basic_block *, Inst *> bb2memory_flag;
  std::map<Basic_block *, Inst *> bb2memory_indef;
  std::map<Basic_block *, Inst *> bb2memory_as1;
  std::map<Basic_block *, Inst *> bb2memory_flag_as1;
  std::map<Basic_block *, Inst *> bb2memory_indef_as1;

  // Used by Op::GET_MEM_STATE/Op::SET_MEM_STATE to save/restore the
  // full memory state.
  std::map<Inst *, Mem_state> inst2mem_state;

  // List of the mem_id for the constant memory blocks.
  std::vector<Inst *> const_ids;

  // Table for mapping original instructions to the corresponding new
  // instruction in destination function.
  std::unordered_map<Inst *, Inst *> translate;

  Cse cse;

  bool has_tgt = false;

  // The memory state before src and tgt. This is used to have identical
  // start state for both src and tgt.
  Inst *memory;
  Inst *memory_flag;
  Inst *memory_size;
  Inst *memory_indef;

  Basic_block *dest_bb;

  void add_ub(Basic_block *bb, Inst *cond);
  void add_assume_ub(Basic_block *bb, Inst *cond);
  void move_ub_earlier(Function *func);
  void remove_redundant_ub(Function *func);
  std::map<Inst *, std::vector<Inst *>, Inst_comp> prepare_ub(Function *func);
  std::map<Inst *, std::vector<Inst *>, Inst_comp> prepare_ub_assume(Function *func);
  void gen_ite_ub(Inst *cond, const std::vector<Inst *>& path_conds,
		  std::vector<Inst *>& ub_conds, std::vector<Inst *>& result);
  void gen_all_ite_ub(const std::map<Inst *, std::vector<Inst *>,
		      Inst_comp>& bbcond2ub, std::vector<Inst *>& result);
  void generate_ub();
  void verify_generate_ub();
  Inst *get_full_edge_cond(Basic_block *src, Basic_block *dest);
  Inst *build_phi_ite(Basic_block *bb, const std::function<Inst *(Basic_block *)>& pred2inst);
  void build_mem_state(Basic_block *bb, std::map<Basic_block*, Inst *>& map);
  void generate_bb2cond(Basic_block *bb);
  std::pair<Inst *, Inst *> simplify_array_access(Inst *array, Inst *addr, std::map<Inst *, std::pair<Inst *, Inst *>>& cache);
  bool is_local_id(uint64_t id);
  Inst *strip_local_mem(Inst *array, std::map<Inst *, Inst *>& cache);
  bool may_alias(Inst *p1, Inst *p2);
  void convert(Basic_block *bb, Inst *inst, Function_role role);
  void convert2(Inst *inst);

  Inst *get_cmp_inst(const Cse_key& key);
  Inst *value_inst(unsigned __int128 value, uint32_t bitsize);
  Inst *simplify(Inst *inst);
  Inst *canonicalize_and(Inst *inst);
  Inst *canonicalize_and(std::vector<Inst *>& elems);
  Inst *canonicalize_or(Inst *inst);
  Inst *canonicalize_or(std::vector<Inst *>& elems);
  Inst *canonicalize_and_or(Inst *inst);
  Inst *canonicalize_add(Inst *inst);
  bool reprocess_dest_func();
  Inst *cse_icomparison(Op op, Inst *arg1, Inst *arg2);
  bool is_redundant_array_set(Inst *array, Inst *addr, Inst *value,
			      std::unordered_set<Inst *>& visited);

public:
  Inst *build_inst(Op op) final;
  Inst *build_inst(Op op, Inst *arg, bool insert_after = false) final;
  Inst *build_inst(Op op, Inst *arg1, Inst *arg2) final;
  Inst *build_inst(Op op, Inst *arg1, Inst *arg2, Inst *arg3) final;

  Result_state src;
  Result_state tgt;
  Result_state_verify ver;

  Converter(Module *m, bool run_simplify_inst = true);
  ~Converter()
  {
    if (module)
      destroy_module(module);
  }

  void convert_function(Function *func, Function_role role);
  void finalize();
  void verify_finalize();

  Module *module = nullptr;
  Function *dest_func = nullptr;
};

Inst *Cse::get_inst(const Cse_key& key)
{
  auto I = key2inst.find(key);
  if (I != key2inst.end())
    return I->second;

  if (inst_info[(int)key.op].is_commutative)
    {
      Cse_key tmp_key = key;
      std::swap(tmp_key.arg1, tmp_key.arg2);
      I = key2inst.find(tmp_key);
      if (I != key2inst.end())
	return I->second;
    }

  return nullptr;
}

Inst *Converter::value_inst(unsigned __int128 value, uint32_t bitsize)
{
  // BB::value_inst with bitsize > 128 may create multiple instructions.
  // Create the wide constant here instead of fixing it up later.
  if (bitsize > 128)
    {
      Inst *val = dest_bb->value_inst(value, 128);
      Inst *bs = dest_bb->value_inst(bitsize, 32);
      return build_inst(Op::ZEXT, val, bs);
    }
  return dest_bb->value_inst(value, bitsize);
}

Inst *Converter::simplify(Inst *inst)
{
  if (!run_simplify_inst)
    return inst;
  if (!inst->has_lhs())
    return inst;

  if (!processing_canonicalization && inst->op == Op::ADD)
    inst = canonicalize_add(inst);
  else
    inst = simplify_inst(inst, this);

  return inst;
}

// If this is an unsigned comparison x < constant or x <= constant, return
// the largest value of x where this is true.
std::optional<unsigned __int128> ult_upper_bound(Inst *inst)
{
  if (inst->op == Op::ULT
      && inst->args[1]->op == Op::VALUE
      && !is_value_zero(inst->args[1]))
    {
      return inst->args[1]->value() - 1;
    }
  if (inst->op == Op::NOT
      && inst->args[0]->op == Op::ULT
      && inst->args[0]->args[0]->op == Op::VALUE)
    {
      return inst->args[0]->args[0]->value();
    }
  return {};
}

// If this is an unsigned comparison  constant < x or constant <= x, return
// the smallest value of x where this is true.
std::optional<unsigned __int128> ult_lower_bound(Inst *inst)
{
  if (inst->op == Op::ULT
      && inst->args[0]->op == Op::VALUE
      && !is_value_m1(inst->args[0]))
    {
      return inst->args[0]->value() + 1;
    }
  if (inst->op == Op::NOT
      && inst->args[0]->op == Op::ULT
      && inst->args[0]->args[1]->op == Op::VALUE)
    {
      return inst->args[0]->args[1]->value();
    }
  return {};
}

// Return the smallest upper bound of the comparisons in comps that have an
// lt_upper_bound. This is the largest value for which Op::AND of those
// comparisons is true.
std::optional<unsigned __int128> and_ult_upper_bound(std::vector<Inst*>& comps)
{
  std::optional<unsigned __int128> ret;
  for (auto comp : comps)
    {
      std::optional<unsigned __int128> bound = ult_upper_bound(comp);
      if (bound && (!ret || (ret && *bound < *ret)))
	ret = bound;
    }
  return ret;
}

// Return the largest lower bound of the comparisons in comps that have an
// lt_lower_bound. This is the smallest value for which Op::AND of those
// comparisons is true.
std::optional<unsigned __int128> and_ult_lower_bound(std::vector<Inst*>& comps)
{
  std::optional<unsigned __int128> ret;
  for (auto comp : comps)
    {
      std::optional<unsigned __int128> bound = ult_lower_bound(comp);
      if (bound && (!ret || (ret && *ret < *bound)))
	ret = bound;
    }
  return ret;
}

// Return the smallest upper bound of the comparisons in comps that have an
// lt_upper_bound. This is the largest value for which Op::OR of those
// comparisons is true.
std::optional<unsigned __int128> or_ult_upper_bound(std::vector<Inst*>& comps)
{
  std::optional<unsigned __int128> ret;
  for (auto comp : comps)
    {
      std::optional<unsigned __int128> bound = ult_upper_bound(comp);
      if (bound && (!ret || (ret && *ret < *bound)))
	ret = bound;
    }
  return ret;
}

// Return the largest lower bound of the comparisons in comps that have an
// lt_lower_bound. This is the smallest value for which Op::OR of those
// comparisons is true.
std::optional<unsigned __int128> or_ult_lower_bound(std::vector<Inst*>& comps)
{
  std::optional<unsigned __int128> ret;
  for (auto comp : comps)
    {
      std::optional<unsigned __int128> bound = ult_lower_bound(comp);
      if (bound && (!ret || (ret && *bound < *ret)))
	ret = bound;
    }
  return ret;
}

// If this is a signed comparison x < constant or x <= constant, return
// the largest value of x where this is true.
std::optional<__int128> slt_upper_bound(Inst *inst)
{
  if (inst->op == Op::SLT
      && inst->args[1]->op == Op::VALUE
      && !is_value_signed_min(inst->args[1]))
    {
      return inst->args[1]->signed_value() - 1;
    }
  if (inst->op == Op::NOT
      && inst->args[0]->op == Op::SLT
      && inst->args[0]->args[0]->op == Op::VALUE)
    {
      return inst->args[0]->args[0]->signed_value();
    }
  return {};
}

// If this is a signed comparison  constant < x or constant <= x, return
// the smallest value of x where this is true.
std::optional<__int128> slt_lower_bound(Inst *inst)
{
  if (inst->op == Op::SLT
      && inst->args[0]->op == Op::VALUE
      && !is_value_signed_max(inst->args[0]))
    {
      return inst->args[0]->signed_value() + 1;
    }
  if (inst->op == Op::NOT
      && inst->args[0]->op == Op::SLT
      && inst->args[0]->args[1]->op == Op::VALUE)
    {
      return inst->args[0]->args[1]->signed_value();
    }
  return {};
}

// Return the smallest upper bound of the comparisons in comps that have an
// lt_upper_bound. This is the largest value for which Op::AND of those
// comparisons is true.
std::optional<__int128> and_slt_upper_bound(std::vector<Inst*>& comps)
{
  std::optional<__int128> ret;
  for (auto comp : comps)
    {
      std::optional<__int128> bound = slt_upper_bound(comp);
      if (bound && (!ret || (ret && *bound < *ret)))
	ret = bound;
    }
  return ret;
}

// Return the largest lower bound of the comparisons in comps that have an
// lt_lower_bound. This is the smallest value for which Op::AND of those
// comparisons is true.
std::optional<__int128> and_slt_lower_bound(std::vector<Inst*>& comps)
{
  std::optional<__int128> ret;
  for (auto comp : comps)
    {
      std::optional<__int128> bound = slt_lower_bound(comp);
      if (bound && (!ret || (ret && *ret < *bound)))
	ret = bound;
    }
  return ret;
}

// Return the smallest upper bound of the comparisons in comps that have an
// lt_upper_bound. This is the largest value for which Op::OR of those
// comparisons is true.
std::optional<__int128> or_slt_upper_bound(std::vector<Inst*>& comps)
{
  std::optional<__int128> ret;
  for (auto comp : comps)
    {
      std::optional<__int128> bound = slt_upper_bound(comp);
      if (bound && (!ret || (ret &&  *ret < *bound)))
	ret = bound;
    }
  return ret;
}

// Return the largest lower bound of the comparisons in comps that have an
// lt_lower_bound. This is the smallest value for which Op::OR of those
// comparisons is true.
std::optional<__int128> or_slt_lower_bound(std::vector<Inst*>& comps)
{
  std::optional<__int128> ret;
  for (auto comp : comps)
    {
      std::optional<__int128> bound = slt_lower_bound(comp);
      if (bound && (!ret || (ret && *bound < *ret)))
	ret = bound;
    }
  return ret;
}

// Canonicalize chains of Op::AND to the form:
//   (and (and (and (and e1, e2), e3), e4) ...
Inst *Converter::canonicalize_and(Inst *inst)
{
  if (!run_simplify_inst
      || inst->op != Op::AND
      || inst->bitsize != 1)
    return inst;
  if (canonicalized_and.contains(inst))
    return canonicalized_and[inst];

  // Collect the elements.
  std::vector<Inst *> elems;
  flatten(Op::AND, inst, elems);

  Inst *new_inst =  canonicalize_and(elems);
  canonicalized_and[inst] = new_inst;
  return new_inst;
}

Inst *Converter::canonicalize_and(std::vector<Inst *>& elems)
{
  Inst_comp inst_comp;
  std::sort(elems.begin(), elems.end(), inst_comp);
  elems.erase(std::unique(elems.begin(), elems.end()), elems.end());
  if (elems.size() == 1)
    return elems[0];

  // x & !x -> 0
  {
    std::vector<Inst *> negated;
    std::vector<Inst *> non_negated;
    negated.reserve(elems.size());
    non_negated.reserve(elems.size());
    for (auto elem : elems)
      {
	if (elem->op == Op::NOT)
	  negated.push_back(elem->args[0]);
	else
	  non_negated.push_back(elem);
      }
    std::vector<Inst *> tmp;
    std::sort(negated.begin(), negated.end(), inst_comp);
    std::set_intersection(non_negated.begin(), non_negated.end(),
			  negated.begin(), negated.end(),
			  std::back_inserter(tmp), inst_comp);
    if (!tmp.empty())
      return value_inst(0, 1);
  }

  // Eliminate redundant comparison with a constant. For example:
  //   x > 3 && x > 4
  // is simplified to x > 4.
  bool new_comparisons_added = false;
  {
    std::map<Inst*, std::vector<Inst*>, Inst_comp> ult_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> slt_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> eq_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> not_eq_comps;
    std::vector<Inst *> erase;

    // Collect Op::ULT, Op::ULE, and Op::EQ between an instruction and
    // a constant.
    for (auto elem : elems)
      {
	if (elem->op == Op::EQ)
	  {
	    if (elem->args[1]->op == Op::VALUE)
	      eq_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::EQ)
	  {
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      not_eq_comps[elem->args[0]->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::ULT)
	  {
	    if (elem->args[0]->op == Op::VALUE)
	      ult_comps[elem->args[1]].push_back(elem);
	    if (elem->args[1]->op == Op::VALUE)
	      ult_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::ULT)
	  {
	    if (elem->args[0]->args[0]->op == Op::VALUE)
	      ult_comps[elem->args[0]->args[1]].push_back(elem);
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      ult_comps[elem->args[0]->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::SLT)
	  {
	    if (elem->args[0]->op == Op::VALUE)
	      slt_comps[elem->args[1]].push_back(elem);
	    if (elem->args[1]->op == Op::VALUE)
	      slt_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::SLT)
	  {
	    if (elem->args[0]->args[0]->op == Op::VALUE)
	      slt_comps[elem->args[0]->args[1]].push_back(elem);
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      slt_comps[elem->args[0]->args[0]].push_back(elem);
	  }
      }

    for (auto& [x, comps] : eq_comps)
      {
	// The expression is false if we have more than one equality
	// comparison, as the comparisons must then be conflicting,
	// such as
	//   x == 1 & x == 2
	if (comps.size() > 1)
	  return value_inst(0, 1);

	// Expressions such as
	//   x == 1 & x != 2 & x != 3
	// can be simplified to just
	//   x == 1
	// Note: We know the constants differ because x & !x has
	// been eliminated above.
	if (not_eq_comps.contains(x))
	  {
	    std::vector<Inst *>& ne_comps = not_eq_comps[x];
	    erase.insert(erase.end(), ne_comps.begin(), ne_comps.end());
	    ne_comps.clear();
	  }
      }

    // Eliminate redundant comparisons for Op::ULT.
    for (auto& [x, comps] : ult_comps)
      {
	// Find the value of the equality comparison, if any.
	std::optional<unsigned __int128> eq_val;
	if (eq_comps.contains(x))
	  {
	    assert(eq_comps[x].size() == 1);
	    Inst *eq = eq_comps[x][0];
	    eq_val = eq->args[1]->value();
	  }

	// Find the largest and smallest values x may have for the
	// expression to be true.
	std::optional<unsigned __int128> upper_bound =
	  and_ult_upper_bound(comps);
	std::optional<unsigned __int128> lower_bound =
	  and_ult_lower_bound(comps);

	// Handle inconsistent upper/lower bounds, such as
	//   x < 5 && x > 5
	if (lower_bound && upper_bound && *upper_bound < *lower_bound)
	  return value_inst(0, 1);

	if (eq_val)
	  {
	    // The expression is false in cases such as
	    //   x == 0 && x > 4
	    // where an equality comparison is not consistent with the
	    // comparisons for upper_bound and lower_bound.
	    if (upper_bound && *upper_bound < *eq_val)
	      return value_inst(0, 1);
	    if (lower_bound && *eq_val < *lower_bound)
	      return value_inst(0, 1);

	    // The comparisons in ult_comps are consistent with the
	    // equality comparison, but this means all of them are
	    // redundant.
	    erase.insert(erase.end(), comps.begin(), comps.end());
	    continue;
	  }
	else if (upper_bound && lower_bound && *upper_bound == *lower_bound)
	  {
	    Inst *val_inst = value_inst(*upper_bound, x->bitsize);
	    elems.push_back(build_inst(Op::EQ, x, val_inst));
	    new_comparisons_added = true;

	    // The comparisons in ult_comps are consistent with the
	    // equality comparison, but this means all of them are
	    // redundant.
	    erase.insert(erase.end(), comps.begin(), comps.end());
	    continue;
	  }

	// Eliminate the ult_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	for (auto comp : comps)
	  {
	    std::optional<unsigned __int128> ubnd = ult_upper_bound(comp);
	    if (ubnd && upper_bound && *upper_bound < *ubnd)
	      erase.push_back(comp);
	    std::optional<unsigned __int128> lbnd = ult_lower_bound(comp);
	    if (lbnd && lower_bound && *lbnd < *lower_bound)
	      erase.push_back(comp);
	  }

	// Eliminate the not_eq_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	for (auto comp : not_eq_comps[x])
	  {
	    Inst *value_inst = comp->args[0]->args[1];
	    unsigned __int128 value = value_inst->value();
	    if (upper_bound && *upper_bound < value )
	      erase.push_back(comp);
	    if (lower_bound && value < *lower_bound)
	      erase.push_back(comp);

	    // Expressions such as
	    //   x <= 4 && x != 4
	    // can be simplified to x < 4.
	    //
	    // We do this by adding a new comparison x < 4 and running
	    // canonicalize_and a second time to get rid of the now
	    // redundant instructions.
	    if (upper_bound && *upper_bound == value)
	      {
		elems.push_back(build_inst(Op::ULT, x, value_inst));
		erase.push_back(comp);
		new_comparisons_added = true;
	      }
	    if (lower_bound && value == *lower_bound)
	      {
		elems.push_back(build_inst(Op::ULT, value_inst, x));
		erase.push_back(comp);
		new_comparisons_added = true;
	      }
	  }
      }

    // Eliminate redundant comparisons for Op::SLT.
    for (auto& [x, comps] : slt_comps)
      {
	// Find the value of the equality comparison, if any.
	std::optional<__int128> eq_val;
	if (eq_comps.contains(x))
	  {
	    assert(eq_comps[x].size() == 1);
	    Inst *eq = eq_comps[x][0];
	    eq_val = eq->args[1]->signed_value();
	  }

	// Find the largest and smallest values x may have for the
	// expression to be true.
	std::optional<__int128> upper_bound =
	  and_slt_upper_bound(comps);
	std::optional<__int128> lower_bound =
	  and_slt_lower_bound(comps);

	// Handle inconsistent upper/lower bounds, such as
	//   x < 5 && x > 5
	if (lower_bound && upper_bound && *upper_bound < *lower_bound)
	  return value_inst(0, 1);

	if (eq_val)
	  {
	    // The expression is false in cases such as
	    //   x == 0 && x > 4
	    // where an equality comparison is not consistent with the
	    // comparisons for upper_bound and lower_bound.
	    if (upper_bound && *upper_bound < *eq_val)
	      return value_inst(0, 1);
	    if (lower_bound && *eq_val < *lower_bound)
	      return value_inst(0, 1);

	    // The comparisons in slt_comps are consistent with the
	    // equality comparison, but this means all of them are
	    // redundant.
	    erase.insert(erase.end(), comps.begin(), comps.end());
	    continue;
	  }
	else if (upper_bound && lower_bound && *upper_bound == *lower_bound)
	  {
	    Inst *val_inst = value_inst(*upper_bound, x->bitsize);
	    elems.push_back(build_inst(Op::EQ, x, val_inst));
	    new_comparisons_added = true;

	    // The comparisons in slt_comps are consistent with the
	    // equality comparison, but this means all of them are
	    // redundant.
	    erase.insert(erase.end(), comps.begin(), comps.end());
	    continue;
	  }

	// Eliminate the slt_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	for (auto comp : comps)
	  {
	    std::optional<__int128> ubnd = slt_upper_bound(comp);
	    if (ubnd && upper_bound && *upper_bound < *ubnd)
	      erase.push_back(comp);
	    std::optional<__int128> lbnd = slt_lower_bound(comp);
	    if (lbnd && lower_bound && *lbnd < *lower_bound)
	      erase.push_back(comp);
	  }

	// Eliminate the not_eq_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	for (auto comp : not_eq_comps[x])
	  {
	    Inst *value_inst = comp->args[0]->args[1];
	    __int128 value = value_inst->signed_value();
	    if (upper_bound && *upper_bound < value )
	      erase.push_back(comp);
	    if (lower_bound && value < *lower_bound)
	      erase.push_back(comp);

	    // Expressions such as
	    //   x <= 4 && x != 4
	    // can be simplified to x < 4.
	    //
	    // We do this by adding a new comparison x < 4 and running
	    // canonicalize_and a second time to get rid of the now
	    // redundant instructions.
	    if (upper_bound && *upper_bound == value)
	      {
		elems.push_back(build_inst(Op::SLT, x, value_inst));
		erase.push_back(comp);
		new_comparisons_added = true;
	      }
	    if (lower_bound && value == *lower_bound)
	      {
		elems.push_back(build_inst(Op::SLT, value_inst, x));
		erase.push_back(comp);
		new_comparisons_added = true;
	      }
	  }
      }

    if (new_comparisons_added)
      {
	std::sort(elems.begin(), elems.end(), inst_comp);
	elems.erase(std::unique(elems.begin(), elems.end()), elems.end());
      }
    std::sort(erase.begin(), erase.end(), inst_comp);
    erase.erase(std::unique(erase.begin(), erase.end()), erase.end());
    std::vector<Inst *> tmp;
    tmp.reserve(elems.size());
    std::set_difference(elems.begin(), elems.end(),
			erase.begin(), erase.end(),
			std::back_inserter(tmp), inst_comp);
    elems = std::move(tmp);
  }

  assert(!elems.empty());
  if (elems.size() == 1)
    return *elems.begin();

  // Generate the sequence.
  bool orig_run_simplify_inst = run_simplify_inst;
  run_simplify_inst = false;
  auto first = elems.begin();
  auto second = std::next(first);
  Inst *new_inst = build_inst(Op::AND, *first, *second);
  for (auto it = std::next(second); it != elems.end(); ++it)
    {
      new_inst = build_inst(Op::AND, new_inst, *it);
    }
  run_simplify_inst = orig_run_simplify_inst;

  if (new_comparisons_added && new_inst->op == Op::AND)
    new_inst = canonicalize_and(new_inst);

  canonicalized_and[new_inst] = new_inst;
  return new_inst;
}

// Canonicalize chains of Op::OR to the form:
//   (or (or (or (or e1, e2), e3), e4) ...
Inst *Converter::canonicalize_or(Inst *inst)
{
  if (!run_simplify_inst
      || inst->op != Op::OR
      || inst->bitsize != 1)
    return inst;
  if (canonicalized_or.contains(inst))
    return canonicalized_or[inst];

  // Collect the elements.
  std::vector<Inst *> elems;
  flatten(Op::OR, inst, elems);

  Inst *new_inst =  canonicalize_or(elems);
  canonicalized_or[inst] = new_inst;
  return new_inst;
}

Inst *Converter::canonicalize_or(std::vector<Inst *>& elems)
{
  Inst_comp inst_comp;
  std::sort(elems.begin(), elems.end(), inst_comp);
  elems.erase(std::unique(elems.begin(), elems.end()), elems.end());
  if (elems.size() == 1)
    return elems[0];

  // x | !x -> 1
  {
    std::vector<Inst *> negated;
    std::vector<Inst *> non_negated;
    negated.reserve(elems.size());
    non_negated.reserve(elems.size());
    for (auto elem : elems)
      {
	if (elem->op == Op::NOT)
	  negated.push_back(elem->args[0]);
	else
	  non_negated.push_back(elem);
      }
    std::vector<Inst *> tmp;
    std::sort(negated.begin(), negated.end(), inst_comp);
    std::set_intersection(non_negated.begin(), non_negated.end(),
			  negated.begin(), negated.end(),
			  std::back_inserter(tmp), inst_comp);
    if (!tmp.empty())
      return value_inst(1, 1);
  }

  // Eliminate redundant comparison with a constant. For example:
  //   x > 3 || x > 4
  // is simplified to x > 3.
  bool new_comparisons_added = false;
  {
    std::map<Inst*, std::vector<Inst*>, Inst_comp> ult_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> slt_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> eq_comps;
    std::map<Inst*, std::vector<Inst*>, Inst_comp> not_eq_comps;
    std::vector<Inst *> erase;

    // Collect Op::ULT, Op::ULE, and Op::EQ between an instruction and
    // a constant.
    for (auto elem : elems)
      {
	if (elem->op == Op::EQ)
	  {
	    if (elem->args[1]->op == Op::VALUE)
	      eq_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::EQ)
	  {
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      not_eq_comps[elem->args[0]->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::ULT)
	  {
	    if (elem->args[0]->op == Op::VALUE)
	      ult_comps[elem->args[1]].push_back(elem);
	    if (elem->args[1]->op == Op::VALUE)
	      ult_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::ULT)
	  {
	    if (elem->args[0]->args[0]->op == Op::VALUE)
	      ult_comps[elem->args[0]->args[1]].push_back(elem);
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      ult_comps[elem->args[0]->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::SLT)
	  {
	    if (elem->args[0]->op == Op::VALUE)
	      slt_comps[elem->args[1]].push_back(elem);
	    if (elem->args[1]->op == Op::VALUE)
	      slt_comps[elem->args[0]].push_back(elem);
	  }
	else if (elem->op == Op::NOT && elem->args[0]->op == Op::SLT)
	  {
	    if (elem->args[0]->args[0]->op == Op::VALUE)
	      slt_comps[elem->args[0]->args[1]].push_back(elem);
	    if (elem->args[0]->args[1]->op == Op::VALUE)
	      slt_comps[elem->args[0]->args[0]].push_back(elem);
	  }
      }

    for (auto& [x, comps] : not_eq_comps)
      {
	// The expression is true if we have more than one not equality
	// comparison, as the comparisons must then be conflicting,
	// such as
	//   x != 1 || x != 2
	if (comps.size() > 1)
	  return value_inst(1, 1);

	// Expressions such as
	//   x != 1 || x == 2 || x == 3
	// can be simplified to just
	//   x != 1
	// Note: We know the constants differ because x || !x has
	// been eliminated above.
	if (eq_comps.contains(x))
	  {
	    std::vector<Inst *>& comps_eq = eq_comps[x];
	    erase.insert(erase.end(), comps_eq.begin(), comps_eq.end());
	    comps_eq.clear();
	  }
      }

    // Eliminate redundant comparisons for Op::ULT.
    for (auto& [x, comps] : ult_comps)
      {
	// Find the value of the not equality comparison, if any.
	std::optional<unsigned __int128> not_eq_val;
	if (not_eq_comps.contains(x))
	  {
	    assert(not_eq_comps[x].size() == 1);
	    Inst *eq_inst = not_eq_comps[x][0]->args[0];
	    not_eq_val = eq_inst->args[1]->value();
	  }

	// Find the largest and smallest values x may have for the
	// expression to be true.
	std::optional<unsigned __int128> upper_bound =
	  or_ult_upper_bound(comps);
	std::optional<unsigned __int128> lower_bound =
	  or_ult_lower_bound(comps);

	// Handle cases where not_eq together with the range makes the
	// expression always true, such as
	//   x < 7 || x != 4
	if (not_eq_val)
	  {
	    if (upper_bound && *not_eq_val <= *upper_bound)
	      return value_inst(1, 1);
	    if (lower_bound && *lower_bound <= *not_eq_val)
	      return value_inst(1, 1);
	  }

	// Handle overlapping upper/lower bounds, such as
	//   x < 7 || x > 5
	if (lower_bound && upper_bound && *lower_bound < *upper_bound)
	  return value_inst(1, 1);

	// Eliminate the ult_comps comparisons that are redundant with
	// respect to upper_bound, lower_bound and not_eq.
	for (auto comp : comps)
	  {
	    std::optional<unsigned __int128> ubnd = ult_upper_bound(comp);
	    if (ubnd && upper_bound && *ubnd < *upper_bound)
	      erase.push_back(comp);
	    else if (ubnd && not_eq_val && *ubnd < *not_eq_val)
	      erase.push_back(comp);
	    std::optional<unsigned __int128> lbnd = ult_lower_bound(comp);
	    if (lbnd && lower_bound && *lower_bound < *lbnd)
	      erase.push_back(comp);
	    else if (lbnd && not_eq_val && *not_eq_val < *lbnd)
	      erase.push_back(comp);
	  }

	// Eliminate the eq_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	if (eq_comps.contains(x))
	  {
	    for (auto comp : eq_comps[x])
	      {
		Inst *val_inst = comp->args[1];
		unsigned __int128 value = val_inst->value();
		if (upper_bound && value <= *upper_bound)
		  erase.push_back(comp);
		if (lower_bound && *lower_bound <= value)
		  erase.push_back(comp);

		// Expressions such as
		//   x < 4 || x == 4
		// can be simplified to x <= 4.
		//
		// We do this by adding a new comparison x <= 4 and running
		// canonicalize_and a second time to get rid of the now
		// redundant instructions.
		if (upper_bound && *upper_bound == value)
		  {
		    elems.push_back(build_inst(Op::ULE, x, val_inst));
		    erase.push_back(comp);
		    new_comparisons_added = true;
		  }
		if (lower_bound && value == *lower_bound)
		  {
		    elems.push_back(build_inst(Op::ULE, val_inst, x));
		    erase.push_back(comp);
		    new_comparisons_added = true;
		  }
	      }
	  }
      }

    // Eliminate redundant comparisons for Op::SLT.
    for (auto& [x, comps] : slt_comps)
      {
	// Find the value of the not equality comparison, if any.
	std::optional<__int128> not_eq_val;
	if (not_eq_comps.contains(x))
	  {
	    assert(not_eq_comps[x].size() == 1);
	    Inst *eq_inst = not_eq_comps[x][0]->args[0];
	    not_eq_val = eq_inst->args[1]->signed_value();
	  }

	// Find the largest and smallest values x may have for the
	// expression to be true.
	std::optional<__int128> upper_bound =
	  or_slt_upper_bound(comps);
	std::optional<__int128> lower_bound =
	  or_slt_lower_bound(comps);

	// Handle cases where not_eq together with the range makes the
	// expression always true, such as
	//   x < 7 || x != 4
	if (not_eq_val)
	  {
	    if (upper_bound && *not_eq_val <= *upper_bound)
	      return value_inst(1, 1);
	    if (lower_bound && *lower_bound <= *not_eq_val)
	      return value_inst(1, 1);
	  }

	// Handle overlapping upper/lower bounds, such as
	//   x < 7 || x > 5
	if (lower_bound && upper_bound && *lower_bound < *upper_bound)
	  return value_inst(1, 1);

	// Eliminate the slt_comps comparisons that are redundant with
	// respect to upper_bound, lower_bound and not_eq.
	for (auto comp : comps)
	  {
	    std::optional<__int128> ubnd = slt_upper_bound(comp);
	    if (ubnd && upper_bound && *ubnd < *upper_bound)
	      erase.push_back(comp);
	    else if (ubnd && not_eq_val && *ubnd < *not_eq_val)
	      erase.push_back(comp);
	    std::optional<__int128> lbnd = slt_lower_bound(comp);
	    if (lbnd && lower_bound && *lower_bound < *lbnd)
	      erase.push_back(comp);
	    else if (lbnd && not_eq_val && *not_eq_val < *lbnd)
	      erase.push_back(comp);
	  }

	// Eliminate the eq_comps comparisons that are redundant with
	// respect to upper_bound and lower_bound.
	if (eq_comps.contains(x))
	  {
	    for (auto comp : eq_comps[x])
	      {
		Inst *val_inst = comp->args[1];
		__int128 value = val_inst->signed_value();
		if (upper_bound && value <= *upper_bound)
		  erase.push_back(comp);
		if (lower_bound && *lower_bound <= value)
		  erase.push_back(comp);

		// Expressions such as
		//   x < 4 || x == 4
		// can be simplified to x <= 4.
		//
		// We do this by adding a new comparison x <= 4 and running
		// canonicalize_and a second time to get rid of the now
		// redundant instructions.
		if (upper_bound && *upper_bound == value)
		  {
		    elems.push_back(build_inst(Op::SLE, x, val_inst));
		    erase.push_back(comp);
		    new_comparisons_added = true;
		  }
		if (lower_bound && value == *lower_bound)
		  {
		    elems.push_back(build_inst(Op::SLE, val_inst, x));
		    erase.push_back(comp);
		    new_comparisons_added = true;
		  }
	      }
	  }
      }

    if (new_comparisons_added)
      {
	std::sort(elems.begin(), elems.end(), inst_comp);
	elems.erase(std::unique(elems.begin(), elems.end()), elems.end());
      }
    std::sort(erase.begin(), erase.end(), inst_comp);
    erase.erase(std::unique(erase.begin(), erase.end()), erase.end());
    std::vector<Inst *> tmp;
    tmp.reserve(elems.size());
    std::set_difference(elems.begin(), elems.end(),
			erase.begin(), erase.end(),
			std::back_inserter(tmp), inst_comp);
    elems = std::move(tmp);
  }

  assert(!elems.empty());
  if (elems.size() == 1)
    return elems[0];

  // Generate the sequence.
  bool orig_run_simplify_inst = run_simplify_inst;
  run_simplify_inst = false;
  auto first = elems.begin();
  auto second = std::next(first);
  Inst *new_inst = build_inst(Op::OR, *first, *second);
  for (auto it = std::next(second); it != elems.end(); ++it)
    {
      new_inst = build_inst(Op::OR, new_inst, *it);
    }
  run_simplify_inst = orig_run_simplify_inst;

  if (new_comparisons_added && new_inst->op == Op::OR)
    new_inst = canonicalize_or(new_inst);

  canonicalized_or[new_inst] = new_inst;
  return new_inst;
}

Inst *Converter::canonicalize_and_or(Inst *inst)
{
  if (inst->bitsize == 1)
    {
      if (inst->op == Op::AND)
	return canonicalize_and(inst);
      if (inst->op == Op::OR)
	return canonicalize_or(inst);
    }
  return inst;
}

// Canonicalize chains of Op::ADD to the form:
//   (add (add (add (add e1, e2), e3), e4) ...
Inst *Converter::canonicalize_add(Inst *inst)
{
  assert(inst->op == Op::ADD);

  // Collect the elements.
  std::vector<Inst *> elems;
  elems.reserve(100);
  flatten(Op::ADD, inst, elems);
  Inst_comp_add comp;
  std::sort(elems.begin(), elems.end(), comp);
  assert(elems.size() >= 2);

  // Generate the sequence.
  processing_canonicalization = true;
  Inst *new_inst = build_inst(inst->op, elems[0], elems[1]);
  for (size_t i = 2; i < elems.size(); i++)
    new_inst = build_inst(Op::ADD, new_inst, elems[i]);
  processing_canonicalization = false;

  return new_inst;
}

bool Cse::is_min_max(Inst *arg1, Inst *arg2, Inst *arg3)
{
  if (arg1->op == Op::SLT || arg1->op == Op::ULT)
    if ((arg1->args[0] == arg2 && arg1->args[1] == arg3)
	|| (arg1->args[1] == arg2 && arg1->args[0] == arg3))
      return true;
  return false;
}

// min/max can be written in either of two ways:
//   ite (ult x, y), x, y
//   ite (ult y, x), y, x
// Check if we already have an instruction using the other form.
Inst *Cse::cse_min_max(Inst *arg1, Inst *arg2, Inst *arg3)
{
  const Cse_key cmp_key(arg1->op, arg1->args[1], arg1->args[0]);
  Inst *cmp_inst = get_inst(cmp_key);
  if (!cmp_inst)
    return nullptr;

  const Cse_key key(Op::ITE, cmp_inst, arg3, arg2);
  return get_inst(key);
}

Inst *Converter::cse_icomparison(Op op, Inst *arg1, Inst *arg2)
{
  // ult x, c <--> not (ult c-1, x)
  if (op == Op::ULT && arg2->op == Op::VALUE && !is_value_zero(arg2))
    {
      Inst *val = arg1->bb->value_inst(arg2->value() - 1, arg1->bitsize);
      Inst *cmp = cse.get_inst(op, val, arg1);
      if (cmp)
	return build_inst(Op::NOT, cmp);
    }

  // slt x, c <--> not (slt c-1, x)
  if (op == Op::SLT && arg2->op == Op::VALUE && !is_value_signed_min(arg2))
    {
      Inst *val = arg1->bb->value_inst(arg2->signed_value() - 1, arg1->bitsize);
      Inst *cmp = cse.get_inst(op, val, arg1);
      if (cmp)
	return build_inst(Op::NOT, cmp);
    }

  // ult c, x <--> not (ult x, c+1)
  if (op == Op::ULT && arg1->op == Op::VALUE && !is_value_m1(arg1))
    {
      Inst *val = arg1->bb->value_inst(arg1->value() + 1, arg1->bitsize);
      Inst *cmp = cse.get_inst(op, arg2, val);
      if (cmp)
	return build_inst(Op::NOT, cmp);
    }

  // slt c, x <--> not (slt x, c+1)
  if (op == Op::SLT && arg1->op == Op::VALUE && !is_value_signed_max(arg1))
    {
      Inst *val = arg1->bb->value_inst(arg1->signed_value() + 1, arg1->bitsize);
      Inst *cmp = cse.get_inst(op, arg2, val);
      if (cmp)
	return build_inst(Op::NOT, cmp);
    }

  return nullptr;
}

Inst *Converter::build_inst(Op op)
{
  Inst *inst = cse.get_inst(op);
  if (!inst)
    {
      inst = dest_bb->build_inst(op);
      cse.set_inst(inst, op);
    }
  return inst;
}

Inst *Converter::build_inst(Op op, Inst *arg, bool insert_after)
{
  if (op == Op::NOT && arg->bitsize == 1)
    {
      assert(!insert_after);
      Inst *inst = cse.get_inst(op, arg);
      if (inst)
	return inst;

      if (arg->op == Op::AND)
	{
	  std::vector<Inst *> elems;
	  flatten(Op::AND, arg, elems);
	  for (size_t i = 0; i < elems.size(); i++)
	    elems[i] = build_inst(Op::NOT, elems[i]);
	  Inst *inst = canonicalize_or(elems);
	  cse.set_inst(inst, op, arg);
	  return inst;
	}
      if (arg->op == Op::OR)
	{
	  std::vector<Inst *> elems;
	  flatten(Op::OR, arg, elems);
	  for (size_t i = 0; i < elems.size(); i++)
	    elems[i] = build_inst(Op::NOT, elems[i]);
	  Inst *inst = canonicalize_and(elems);
	  cse.set_inst(inst, op, arg);
	  return inst;
	}
    }
  else
    arg = canonicalize_and_or(arg);
  Inst *inst = cse.get_inst(op, arg);
  if (!inst)
    {
      inst = dest_bb->build_inst(op, arg);
      if (insert_after)
	inst->move_after(arg);
      inst = simplify(inst);
      cse.set_inst(inst, op, arg);
    }
  return inst;
}

Inst *Converter::build_inst(Op op, Inst *arg1, Inst *arg2)
{
  if (arg1->bitsize == 1)
    {
      if (op != Op::AND)
	{
	  arg1 = canonicalize_and(arg1);
	  arg2 = canonicalize_and(arg2);
	}
      if (op != Op::OR)
	{
	  arg1 = canonicalize_or(arg1);
	  arg2 = canonicalize_or(arg2);
	}
    }
  Inst *inst = cse.get_inst(op, arg1, arg2);
  if (!inst && inst_info[(int)op].iclass == Inst_class::icomparison)
    inst = cse_icomparison(op, arg1, arg2);
  else if (!inst && (op == Op::AND || op == Op::OR))
    {
      if (op == Op::AND)
	{
	  if (is_value_m1(arg1))
	    return arg2;
	  if (is_value_m1(arg2))
	    return arg1;
	  if (is_value_zero(arg1))
	    return arg1;
	  if (is_value_zero(arg2))
	    return arg2;
	}
      else
	{
	  if (is_value_zero(arg1))
	    return arg2;
	  if (is_value_zero(arg2))
	    return arg1;
	  if (is_value_m1(arg1))
	    return arg1;
	  if (is_value_m1(arg2))
	    return arg2;
	}

      // Check if the expression already exists in a different form.
      if (arg1->bitsize != 1)
	{
	  Inst *not_arg1;
	  if (arg1->op == Op::NOT)
	    not_arg1 = arg1->args[0];
	  else
	    not_arg1 = cse.get_inst(Op::NOT, arg1);
	  Inst *not_arg2;
	  if (arg2->op == Op::NOT)
	    not_arg2 = arg2->args[0];
	  else
	    not_arg2 = cse.get_inst(Op::NOT, arg2);
	  if (not_arg1 && not_arg2)
	    {
	      if (op == Op::AND)
		{
		  inst = cse.get_inst(Op::OR, not_arg1, not_arg2);
		}
	      else
		inst = cse.get_inst(Op::AND, not_arg1, not_arg2);
	      if (inst)
		{
		  inst = build_inst(Op::NOT, inst);
		  cse.set_inst(inst, op, arg1, arg2);
		  return inst;
		}
	    }
	}
    }
  if (!inst)
    {
      if (inst_info[(int)op].is_commutative)
	{
	  // Use the same argument order as canonicalization.
	  if (arg1->op != op && arg2->op == op)
	    std::swap(arg1, arg2);
	  else if (arg1->op == Op::VALUE && arg2->op != Op::VALUE)
	    std::swap(arg1, arg2);
	  else if (arg1->id > arg2->id
		   && !(arg1->op == op && arg2->op != op))
	    std::swap(arg1, arg2);
	}

      inst = dest_bb->build_inst(op, arg1, arg2);
      inst = simplify(inst);
      cse.set_inst(inst, op, arg1, arg2);
    }

  return inst;
}

bool Converter::is_redundant_array_set(Inst *array, Inst *addr, Inst *value, std::unordered_set<Inst *>& visited)
{
  for (;;)
    {
      if (array->op == Op::MEM_FLAG_ARRAY
	  || array->op == Op::MEM_INDEF_ARRAY
	  || array->op == Op::MEM_SIZE_ARRAY)
	return is_value_zero(value);
      else if (array->op == Op::ARRAY_SET_FLAG
	       || array->op == Op::ARRAY_SET_INDEF
	       || array->op == Op::ARRAY_SET_SIZE)
	{
	  if (array->args[1] == addr)
	    return array->args[2] == value;
	  if (may_alias(addr, array->args[1]))
	    return false;
	}
      else if (array->op == Op::ITE)
	{
	  if (!visited.contains(array->args[1])
	      && !is_redundant_array_set(array->args[1], addr, value, visited))
	    return false;
	  else
	    visited.insert(array->args[1]);
	  if (!visited.contains(array->args[2])
	      && !is_redundant_array_set(array->args[2], addr, value, visited))
	    return false;
	  else
	    visited.insert(array->args[2]);
	  return true;
	}
      else
	return false;

      array = array->args[0];
    }
}

Inst *Converter::build_inst(Op op, Inst *arg1, Inst *arg2, Inst *arg3)
{
  arg1 = canonicalize_and_or(arg1);
  arg2 = canonicalize_and_or(arg2);
  arg3 = canonicalize_and_or(arg3);
  if (op == Op::ARRAY_SET_FLAG
      || op == Op::ARRAY_SET_INDEF
      || op == Op::ARRAY_SET_SIZE)
    {
      std::unordered_set<Inst *> visited;
      if (is_redundant_array_set(arg1, arg2, arg3, visited))
	return arg1;
      if (arg1->op == op && arg1->args[1] == arg2)
	return build_inst(op, arg1->args[0], arg2, arg3);
    }
  else if (op == Op::ARRAY_STORE)
    {
      if (arg1->op == op && arg1->args[1] == arg2)
	{
	  if (arg1->args[2] == arg3)
	    return arg1;
	  else
	    return build_inst(op, arg1->args[0], arg2, arg3);
	}
    }
  Inst *inst = cse.get_inst(op, arg1, arg2, arg3);
  if (!inst)
    {
      inst = dest_bb->build_inst(op, arg1, arg2, arg3);
      inst = simplify(inst);
      cse.set_inst(inst, op, arg1, arg2, arg3);
    }

  return inst;
}

Converter::Converter(Module *m, bool run_simplify_inst)
  : run_simplify_inst{run_simplify_inst}
{
  module = create_module(m->ptr_bits, m->ptr_id_bits, m->ptr_offset_bits);
  dest_func = module->build_function("check");
  dest_bb = dest_func->build_bb();

  memory = build_inst(Op::MEM_ARRAY);
  memory_indef = build_inst(Op::MEM_INDEF_ARRAY);
  memory_flag = build_inst(Op::MEM_FLAG_ARRAY);
  memory_size = build_inst(Op::MEM_SIZE_ARRAY);
}

void Converter::add_ub(Basic_block *bb, Inst *cond)
{
  cond = canonicalize_and_or(cond);
  if (cond->op == Op::VALUE && cond->value() == 0)
    return;

  if (cond->op == Op::OR)
    {
      std::vector<Inst *> elems;
      flatten(Op::OR, cond, elems);
      for (auto elem : elems)
	bb2ub[bb].push_back(elem);
    }
  else
    bb2ub[bb].push_back(cond);
}

void Converter::add_assume_ub(Basic_block *bb, Inst *cond)
{
  cond = build_inst(Op::NOT, cond);
  if (cond->op == Op::VALUE && cond->value() == 0)
    return;

  if (cond->op == Op::OR)
    {
      std::vector<Inst *> elems;
      flatten(Op::OR, cond, elems);
      for (auto elem : elems)
	bb2ub_assume[bb].push_back(elem);
    }
  else
    bb2ub_assume[bb].push_back(cond);
}

bool is_always_ub(const std::vector<Inst *>& v)
{
  return v.size() == 1 && is_value_one(v[0]);
}

// Canonicalize a list of UB conditions:
//  * Sort the elements according to Inst_comp.
//  * Remove duplicates.
//  * If `true` is in the set, then all other elements are removed.
void canonicalize_ub_set(std::vector<Inst *>& v)
{
  for (auto cond : v)
    {
      if (is_value_one(cond))
	{
	  v.clear();
	  v.push_back(cond);
	  break;
	}
    }
  Inst_comp comp;
  std::sort(v.begin(), v.end(), comp);
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

// Duplicate UB checks on dominating BBs when they are checked on all paths.
// We assume the vectors in bb2ub are sorted with Inst_comp, and "always UB"
// basic blocks only have one element.
void Converter::move_ub_earlier(Function *func)
{
  Inst_comp comp;
  for (int i = func->bbs.size() - 1; i >= 0; i--)
    {
      Basic_block *bb = func->bbs[i];
      std::vector<Inst *>& ub_set = bb2ub[bb];
      if (is_always_ub(ub_set))
	continue;

      // Find the UB checks that are performed on all paths from this BB.
      std::vector<Inst *> checked_ub;
      if (bb->succs.size() == 1)
	checked_ub = bb2ub.at(bb->succs[0]);
      else if (bb->succs.size() > 1)
	{
	  bool always_ub = true;
	  for (auto succ : bb->succs)
	    {
	      std::vector<Inst *>& succ_ub = bb2ub.at(succ);
	      if (is_always_ub(succ_ub))
		continue;
	      if (always_ub)
		{
		  // This is the first successor to handle.
		  always_ub = false;
		  checked_ub = succ_ub;
		}
	      else
		{
		  std::vector<Inst*> tmp;
		  tmp.reserve(checked_ub.size());
		  std::set_intersection(succ_ub.begin(), succ_ub.end(),
					checked_ub.begin(), checked_ub.end(),
					std::back_inserter(tmp), comp);
		  checked_ub = std::move(tmp);
		}
	    }
	  if (always_ub)
	    {
	      assert(checked_ub.empty());
	      checked_ub.push_back(value_inst(1, 1));
	    }
	}

      // Add the checks to the current BB.
      ub_set.insert(ub_set.begin(), checked_ub.begin(), checked_ub.end());
      canonicalize_ub_set(ub_set);
    }
}

// For all basic blocks, remove UB that have already been checked on all
// paths to the BB.
void Converter::remove_redundant_ub(Function *func)
{
  Inst_comp comp;
  std::map<Basic_block*, std::vector<Inst*>> bb2checked_ub;
  for (auto bb : func->bbs)
    {
      std::vector<Inst *>& ub_set = bb2ub[bb];

      // Find the UB checks that are performed on all paths to this BB.
      std::vector<Inst *> checked_ub;
      if (bb->preds.size() == 1)
	checked_ub = bb2checked_ub.at(bb->preds[0]);
      else if (bb->preds.size() > 1)
	{
	  bool always_ub = true;
	  for (auto pred : bb->preds)
	    {
	      std::vector<Inst *>& pred_ub = bb2checked_ub.at(pred);
	      if (is_always_ub(pred_ub))
		continue;
	      if (always_ub)
		{
		  // This is the first predecessor to handle.
		  always_ub = false;
		  checked_ub = pred_ub;
		}
	      else
		{
		  std::vector<Inst *> tmp;
		  tmp.reserve(checked_ub.size());
		  std::set_intersection(pred_ub.begin(), pred_ub.end(),
					checked_ub.begin(), checked_ub.end(),
					std::back_inserter(tmp), comp);
		  checked_ub = std::move(tmp);
		}
	    }
	  if (always_ub)
	    {
	      assert(checked_ub.empty());
	      checked_ub.push_back(value_inst(1, 1));
	    }
	}

      // Remove UB that are already checked by the predecessor BBs.
      if (is_always_ub(checked_ub))
	{
	  // All predecessors are always UB, so the UB in this
	  // BB does not affect the result.
	  ub_set.clear();
	}
      else
	{
	  std::vector<Inst*> tmp;
	  std::set_difference(ub_set.begin(), ub_set.end(),
			      checked_ub.begin(), checked_ub.end(),
			      std::back_inserter(tmp), comp);
	  ub_set = std::move(tmp);
	}

      // Add the checks to the current BB.
      checked_ub.insert(checked_ub.begin(), ub_set.begin(), ub_set.end());
      canonicalize_ub_set(checked_ub);
      bb2checked_ub.emplace(bb, std::move(checked_ub));
    }
}

std::map<Inst *, std::vector<Inst *>, Inst_comp> Converter::prepare_ub(Function *func)
{
  for (auto bb : func->bbs)
    canonicalize_ub_set(bb2ub[bb]);

  move_ub_earlier(func);
  remove_redundant_ub(func);

  // Merge the UB from the basic blocks with the same path condition.
  std::map<Inst *, std::vector<Inst *>, Inst_comp> bbcond2ub;
  for (auto bb : func->bbs)
    {
      if (!bb2ub[bb].empty())
	{
	  const std::vector<Inst *>& bb_ub = bb2ub[bb];
	  std::vector<Inst *>& cond_ub = bbcond2ub[bb2cond.at(bb)];
	  cond_ub.insert(cond_ub.begin(), bb_ub.begin(), bb_ub.end());
	}
    }
  for (auto& [_, ub_set] : bbcond2ub)
    canonicalize_ub_set(ub_set);

  return bbcond2ub;
}

std::map<Inst *, std::vector<Inst *>, Inst_comp> Converter::prepare_ub_assume(Function *func)
{
  // Merge the UB from the basic blocks with the same path condition.
  std::map<Inst *, std::vector<Inst *>, Inst_comp> bbcond2ub_assume;
  for (auto bb : func->bbs)
    {
      if (bb2ub_assume.contains(bb))
	{
	  const std::vector<Inst *>& bb_ub = bb2ub_assume[bb];
	  std::vector<Inst *>& cond_ub = bbcond2ub_assume[bb2cond.at(bb)];
	  cond_ub.insert(cond_ub.begin(), bb_ub.begin(), bb_ub.end());
	}
    }
  for (auto& [_, ub_set] : bbcond2ub_assume)
    canonicalize_ub_set(ub_set);

  return bbcond2ub_assume;
}

// Generate Op::ITE_UB for one UB condition.
void Converter::gen_ite_ub(Inst *cond, const std::vector<Inst *>& path_conds, std::vector<Inst *>& ub_conds, std::vector<Inst *>& result)
{
  // It is often beneficial to convert the UB expression to disjunctive
  // normal form as this makes it easier for both canonicalize_and and
  // ite_elim to eliminate redundant operations. This may explode in size
  // for expressions containing a large number of Op::OR, but the common
  // cases we care about have only one Op::OR, so it is fine to limit this
  // to just a few Op::OR.
  auto is_or = [](const Inst* inst) {
    return inst->op == Op::OR;
  };
  auto count = std::count_if(ub_conds.begin(), ub_conds.end(), is_or);
  if (count > 0 && count < 3)
    {
      auto it = std::find_if(ub_conds.begin(), ub_conds.end(), is_or);
      assert(it != ub_conds.end());
      Inst *or_inst = *it;
      assert(or_inst->args[1]->op != Op::OR);
      if (or_inst->args[0]->op != Op::OR)
	{
	  ub_conds.erase(it);
	  std::vector<Inst *> ub_conds2 = ub_conds;
	  ub_conds.push_back(or_inst->args[0]);
	  ub_conds2.push_back(or_inst->args[1]);
	  gen_ite_ub(cond, path_conds, ub_conds, result);
	  gen_ite_ub(cond, path_conds, ub_conds2, result);
	  return;
	}
    }

  for (size_t i = 0; i < ub_conds.size(); i++)
    {
      for (auto cnd : path_conds)
	{
	  std::optional<bool> spec =
	    specialize_cond_true(ub_conds[i], cnd);
	  if (spec)
	    ub_conds[i] = value_inst(*spec, 1);
	}
    }
  Inst *inst = canonicalize_and(ub_conds);
  if (!is_value_zero(inst))
    result.push_back(build_inst(Op::ITE_UB, cond, inst, value_inst(0, 1)));
}

void Converter::gen_all_ite_ub(const std::map<Inst *, std::vector<Inst *>, Inst_comp>& bbcond2ub, std::vector<Inst *>& result)
{
  for (auto& [cond, ub_set] : bbcond2ub)
    {
      std::vector<Inst *> path_conds;
      flatten(Op::AND, cond, path_conds);
      for (auto ub : ub_set)
	{
	  std::vector<Inst *> ub_conds;
	  flatten(Op::AND, ub, ub_conds);
	  gen_ite_ub(cond, path_conds, ub_conds, result);
	}
    }
}

void Converter::generate_ub()
{
  Inst_comp comp;
  std::vector<Inst *> src_ub;
  std::vector<Inst *> tgt_ub;
  gen_all_ite_ub(src_bbcond2ub, src_ub);
  std::sort(src_ub.begin(), src_ub.end(), comp);
  src_ub.erase(std::unique(src_ub.begin(), src_ub.end()), src_ub.end());
  gen_all_ite_ub(tgt_bbcond2ub, tgt_ub);
  std::sort(tgt_ub.begin(), tgt_ub.end(), comp);
  tgt_ub.erase(std::unique(tgt_ub.begin(), tgt_ub.end()), tgt_ub.end());

  std::vector<Inst *> common;
  std::vector<Inst *> src_unique;
  std::vector<Inst *> tgt_unique;
  std::set_intersection(src_ub.begin(), src_ub.end(),
			tgt_ub.begin(), tgt_ub.end(),
			std::back_inserter(common), comp);
  std::set_difference(src_ub.begin(), src_ub.end(),
		      common.begin(), common.end(),
		      std::back_inserter(src_unique), comp);
  std::set_difference(tgt_ub.begin(), tgt_ub.end(),
		      common.begin(), common.end(),
		      std::back_inserter(tgt_unique), comp);

  Inst *common_ub = value_inst(0, 1);
  for (auto ub : common)
    common_ub = build_inst(Op::OR, common_ub, ub);
  Inst *src_unique_ub = value_inst(0, 1);
  for (auto ub : src_unique)
    src_unique_ub = build_inst(Op::OR, src_unique_ub, ub);
  Inst *tgt_unique_ub = value_inst(0, 1);
  for (auto ub : tgt_unique)
    tgt_unique_ub = build_inst(Op::OR, tgt_unique_ub, ub);

  build_inst(Op::SRC_UB, common_ub, src_unique_ub);
  src.unique_ub = src_unique_ub;
  src.common_ub = common_ub;
  if (has_tgt)
    {
      build_inst(Op::TGT_UB, common_ub, tgt_unique_ub);
      tgt.unique_ub = tgt_unique_ub;
      tgt.common_ub = common_ub;
    }
}

void Converter::verify_generate_ub()
{
  Inst *b0 = value_inst(0, 1);
  Inst *ub = value_inst(0, 1);
  for (auto& [cond, insts] : ver_bbcond2ub)
    {
      Inst *bb_ub = value_inst(0, 1);
      for (auto inst : insts)
	{
	  bb_ub = build_inst(Op::OR, bb_ub, inst);
	}
      ub = build_inst(Op::OR, ub, build_inst(Op::ITE_UB, cond, bb_ub, b0));
    }

  Inst *ub_assume = value_inst(0, 1);
  for (auto& [cond, insts] : ver_bbcond2ub_assume)
    {
      Inst *bb_ub = value_inst(0, 1);
      for (auto inst : insts)
	{
	  bb_ub = build_inst(Op::OR, bb_ub, inst);
	}
      ub_assume =
	build_inst(Op::OR, ub_assume, build_inst(Op::ITE_UB, cond, bb_ub, b0));
    }

  build_inst(Op::VER_UB, ub_assume, ub);
  ver.ub = ub;
  ver.ub_assume = ub_assume;
}

Inst *Converter::get_full_edge_cond(Basic_block *src, Basic_block *dest)
{
  if (src->succs.size() == 1)
    return bb2cond.at(src);
  assert(src->succs.size() == 2);
  assert(src->last_inst->op == Op::BR);
  assert(src->last_inst->nof_args == 1);
  Inst *cond = translate.at(src->last_inst->args[0]);
  if (dest != src->succs[0])
    cond = build_inst(Op::NOT, cond);
  return canonicalize_and_or(build_inst(Op::AND, bb2cond.at(src), cond));
}

// Build a chain of ite instructions for a phi-node.
//
// If we have a phi-node with three arguments, where the path conditions for
// the elements are:
//   1. a & b & c
//   2. a & b & !c
//   3. !a & d
// we could build the chain as:
//   ite (!a & d), v3, (ite (a & b & !c), v2, v1)
// But we know that if the phi-node value is used, then at least one of the
// paths must be taken. So we can eliminate a & b in the last ite:
//   ite (!a & d), v3, (ite (!c), v2, v1)
// because if 3. is not true, then one of 1. or 2. must be true.
// In general, if all conditions in a sub-chain share the same element,
// that element can be eliminated.
// This optimization makes it possible to CSE more between src and tgt for
// optimizations that modify the CFG.
Inst *Converter::build_phi_ite(Basic_block *bb, const std::function<Inst *(Basic_block *)>& pred2inst)
{
  assert(bb->preds.size() > 0);

  std::vector<Basic_block *> preds;
  preds.reserve(bb->preds.size());
  for (auto pred : bb->preds)
    {
      Inst *full_cond = get_full_edge_cond(pred, bb);
      if (!is_value_zero(full_cond))
	preds.push_back(pred);
    }

  if (preds.empty())
    return pred2inst(bb->preds.back());
  if (preds.size() == 1)
    return pred2inst(preds.back());

  Inst_comp comp;
  Inst *inst = pred2inst(preds.back());
  std::vector<Inst *> common;
  common.reserve(1000);
  std::vector<Inst *> conds;
  conds.reserve(1000);
  std::vector<Inst*> needed_conds;
  needed_conds.reserve(1000);
  flatten(Op::AND, get_full_edge_cond(preds.back(), bb), common);
  for (int i = preds.size() - 2; i >= 0; i--)
    {
      conds.clear();
      needed_conds.clear();

      Inst *full_cond = get_full_edge_cond(preds[i], bb);
      flatten(Op::AND, full_cond, conds);
      std::sort(conds.begin(), conds.end(), comp);
      conds.erase(std::unique(conds.begin(), conds.end()), conds.end());

      std::vector<Inst*> tmp;
      tmp.reserve(conds.size());
      std::set_intersection(common.begin(), common.end(),
			    conds.begin(), conds.end(),
			    std::back_inserter(tmp), comp);
      common = std::move(tmp);

      needed_conds.reserve(conds.size());
      std::set_difference(conds.begin(), conds.end(),
			  common.begin(), common.end(),
			  std::back_inserter(needed_conds), comp);

      // Create the simplified cond. This may be empty if several
      // successive predecessors have the same condition (this
      // typically happens when simplification after CSE folds them
      // to 0 or 1). Use the original condition if that happens.
      Inst *cond;
      if (needed_conds.empty())
	cond = full_cond;
      else
	{
	  cond = needed_conds[0];
	  for (unsigned j = 0; j < needed_conds.size(); j++)
	    cond = build_inst(Op::AND, cond, needed_conds[j]);
	}

      inst = build_inst(Op::ITE, cond, pred2inst(preds[i]), inst);
    }
  return inst;
}

bool are_all_same(Basic_block *bb, const std::function<Inst *(Basic_block *)>& pred2inst)
{
  assert(bb->preds.size() > 0);
  Inst *inst = pred2inst(bb->preds.back());
  for (int i = bb->preds.size() - 2; i >= 0; i--)
    {
      if (pred2inst(bb->preds[i]) != inst)
	return false;
    }
  return true;
}

void Converter::build_mem_state(Basic_block *bb, std::map<Basic_block*, Inst *>& map)
{
  assert(bb->preds.size() > 0);
  auto pred2inst =
    [&map](Basic_block *pred)
    {
      return map.at(pred);
    };
  Inst *inst;
  if (are_all_same(bb, pred2inst))
    inst = pred2inst(bb->preds[0]);
  else
    inst = build_phi_ite(bb, pred2inst);
  map.insert({bb, inst});
}

void Converter::generate_bb2cond(Basic_block *bb)
{
  Basic_block *dominator = nearest_dominator(bb);
  if (dominator && postdominates(bb, dominator))
    {
      // If the dominator is post dominated by bb, then they have identical
      // conditions.
      bb2cond.insert({bb, bb2cond.at(dominator)});
    }
  else
    {
      // We must build a new condition that reflect the path(s) to this bb.
      Inst *cond = value_inst(0, 1);
      for (auto pred_bb : bb->preds)
	{
	  cond = build_inst(Op::OR, cond, get_full_edge_cond(pred_bb, bb));
	}
      bb2cond.insert({bb, canonicalize_and_or(cond)});
    }
}

// Simplify instructions that take a memory array as the first parameter by:
//  * Implementing store-to-load forwarding (and set-to-get forwarding).
//  * For load/get instructions, attempt to use an "earlier" array when
//    possible (by bypassing non-aliasing store/set in the instruction
//    sequence that generates the array). This helps in several cases:
//     - Load/get instructions become more likely to be CSE'd, especially
//       when vectorizing instructions like:
//         a[0] = a[0] + 1;
//         a[1] = a[1] + 1;
//       In these cases, all loads now reference the same array, so the load
//       instructions in src and vectorized loads in tgt will be CSE:ed.
//     - Load/get instructions are more likely to use the same array,
//       improving the effectiveness of CSE for the generated ITEs for
//       phi nodes of memory arrays.
//     - Using fewer arrays for load/get operations appears to benefit
//       the SMT solver's performance.
std::pair<Inst *, Inst *> Converter::simplify_array_access(Inst *array, Inst *addr, std::map<Inst *, std::pair<Inst *, Inst *>>& cache)
{
  auto I = cache.find(array);
  if (I != cache.end())
    return I->second;

  Inst *orig_array = array;
  Inst *value = nullptr;
  for (;;)
    {
      if (array->op == Op::ITE)
	{
	  Inst *cond = array->args[0];
	  Inst *arg2 = array->args[1];
	  Inst *arg3 = array->args[2];
	  auto [value2, array2] = simplify_array_access(arg2, addr, cache);
	  auto [value3, array3] = simplify_array_access(arg3, addr, cache);
	  if (value2 && value3)
	    value = build_inst(Op::ITE, cond, value2, value3);
	  if (array2 != arg2 || array3 != arg3)
	    array = build_inst(Op::ITE, cond, array2, array3);
	  break;
	}
      else if (array->op == Op::ARRAY_STORE
	       || array->op == Op::ARRAY_SET_SIZE
	       || array->op == Op::ARRAY_SET_FLAG
	       || array->op == Op::ARRAY_SET_INDEF)
	{
	  Inst *store_array = array->args[0];
	  Inst *store_addr = array->args[1];
	  Inst *store_value = array->args[2];
	  if (addr == store_addr)
	    {
	      value = store_value;
	      // Use the original array when a value is found.
	      // This helps loads after loops for types wider than a byte,
	      // preventing the generation of a distinct chain of ITE
	      // instructions for each byte loaded in situations where
	      // store-to-load forwarding of all values is not possible.
	      array = orig_array;
	      break;
	    }
	  else if (!may_alias(addr, store_addr))
	    array = store_array;
	  else
	    break;
	}
      else if (array->op == Op::MEM_INDEF_ARRAY)
	{
	  value = value_inst(0, 8);
	  break;
	}
      else if (array->op == Op::MEM_FLAG_ARRAY)
	{
	  value = value_inst(0, 1);
	  break;
	}
      else if (array->op == Op::MEM_SIZE_ARRAY)
	{
	  value = value_inst(0, array->bb->func->module->ptr_offset_bits);
	  break;
	}
      else
	break;
    }
  cache.insert({orig_array, {value, array}});
  return {value, array};
}

bool Converter::is_local_id(uint64_t id)
{
  assert(id < (1ul << module->ptr_id_bits));
  return id & (1ul << (module->ptr_id_bits - 1));
}

Inst *Converter::strip_local_mem(Inst *array, std::map<Inst *, Inst *>& cache)
{
  auto I = cache.find(array);
  if (I != cache.end())
    return I->second;

  Inst *orig_array = array;
  for (;;)
    {
      if (array->op == Op::ITE)
	{
	  Inst *cond = array->args[0];
	  Inst *arg2 = array->args[1];
	  Inst *arg3 = array->args[2];
	  Inst *array2 = strip_local_mem(arg2, cache);
	  Inst *array3 = strip_local_mem(arg3, cache);
	  if (array2 != arg2 || array3 != arg3)
	    array = build_inst(Op::ITE, cond, array2, array3);
	  break;
	}
      else if (array->op == Op::ARRAY_STORE
	       || array->op == Op::ARRAY_SET_FLAG
	       || array->op == Op::ARRAY_SET_INDEF)
	{
	  Inst *store_array = array->args[0];
	  Inst *store_addr = array->args[1];
	  if (store_addr->op == Op::VALUE)
	    {
	      uint64_t id = store_addr->value() >> module->ptr_id_low;
	      if (is_local_id(id))
		{
		  array = store_array;
		  continue;
		}
	    }
	  break;
	}
      else if (array->op == Op::ARRAY_SET_SIZE)
	{
	  Inst *set_size_array = array->args[0];
	  Inst *set_size_id = array->args[1];
	  if (set_size_id->op == Op::VALUE)
	    {
	      uint64_t id = set_size_id->value();
	      if (is_local_id(id))
		{
		  array = set_size_array;
		  continue;
		}
	    }
	  break;
	}
      else
	break;
    }
  cache.insert({orig_array, array});
  return array;
}

bool Converter::may_alias(Inst *p1, Inst *p2)
{
  if (p1 != p2 && p1->op == Op::VALUE && p2->op == Op::VALUE)
    return false;

  // p + const1 cannot alias p + const2 if the constants differ.
  if (p1->op == Op::ADD && p2->op == Op::ADD
      && p1->args[0] == p2->args[0]
      && p1->args[1]->op == Op::VALUE
      && p2->args[1]->op == Op::VALUE
      && p1->args[1] != p2->args[1])
    return false;

  // p cannot alias p + const if const != 0.
  if (p1->op == Op::ADD
      && p1->args[0] == p2
      && p1->args[1]->op == Op::VALUE
      && p1->args[1]->value() != 0)
    return false;
  if (p2->op == Op::ADD
      && p2->args[0] == p1
      && p2->args[1]->op == Op::VALUE
      && p2->args[1]->value() != 0)
    return false;

  return true;
}

void Converter::convert(Basic_block *bb, Inst *inst, Function_role role)
{
  Inst *new_inst = nullptr;
  if (inst->op == Op::VALUE)
    {
      new_inst = value_inst(inst->value(), inst->bitsize);
    }
  else if (inst->op == Op::LOAD)
    {
      std::map<Inst *, std::pair<Inst *, Inst *>> cache;
      Inst *array = bb2memory.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
      if (!new_inst)
	new_inst = build_inst(Op::ARRAY_LOAD, array, addr);
    }
  else if (inst->op == Op::LOAD_AS1)
    {
      std::map<Inst *, std::pair<Inst *, Inst *>> cache;
      Inst *array = bb2memory_as1.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
      if (!new_inst)
	new_inst = build_inst(Op::ARRAY_LOAD, array, addr);
    }
  else if (inst->op == Op::STORE)
    {
      Inst *array = bb2memory.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_STORE, array, addr, value);
      bb2memory[bb] = array;
      return;
    }
  else if (inst->op == Op::STORE_AS1)
    {
      Inst *array = bb2memory_as1.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_STORE, array, addr, value);
      bb2memory_as1[bb] = array;
      return;
    }
  else if (inst->op == Op::UB)
    {
      add_ub(bb, translate.at(inst->args[0]));
      return;
    }
  else if (inst->op == Op::ASSUME)
    {
      assert(role == Function_role::ver);
      add_assume_ub(bb, translate.at(inst->args[0]));
      return;
    }
  else if (inst->op == Op::SET_MEM_FLAG)
    {
      Inst *array = bb2memory_flag.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_SET_FLAG, array, addr, value);
      bb2memory_flag[bb] = array;
      return;
    }
  else if (inst->op == Op::SET_MEM_FLAG_AS1)
    {
      Inst *array = bb2memory_flag_as1.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_SET_FLAG, array, addr, value);
      bb2memory_flag_as1[bb] = array;
      return;
    }
  else if (inst->op == Op::SET_MEM_INDEF)
    {
      Inst *array = bb2memory_indef.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_SET_INDEF, array, addr, value);
      bb2memory_indef[bb] = array;
      return;
    }
  else if (inst->op == Op::SET_MEM_INDEF_AS1)
    {
      Inst *array = bb2memory_indef_as1.at(bb);
      Inst *addr = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_SET_INDEF, array, addr, value);
      bb2memory_indef_as1[bb] = array;
      return;
    }
  else if (inst->op == Op::SET_MEM_SIZE)
    {
      Inst *array = bb2memory_size.at(bb);
      Inst *id = translate.at(inst->args[0]);
      Inst *value = translate.at(inst->args[1]);
      array = build_inst(Op::ARRAY_SET_SIZE, array, id, value);
      bb2memory_size[bb] = array;
      return;
    }
   else if (inst->op == Op::GET_MEM_INDEF)
     {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = bb2memory_indef.at(bb);
       Inst *addr = translate.at(inst->args[0]);
       std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
       if (!new_inst)
	 new_inst = build_inst(Op::ARRAY_GET_INDEF, array, addr);
     }
   else if (inst->op == Op::GET_MEM_INDEF_AS1)
     {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = bb2memory_indef_as1.at(bb);
       Inst *addr = translate.at(inst->args[0]);
       std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
       if (!new_inst)
	 new_inst = build_inst(Op::ARRAY_GET_INDEF, array, addr);
     }
   else if (inst->op == Op::GET_MEM_FLAG)
     {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = bb2memory_flag.at(bb);
       Inst *addr = translate.at(inst->args[0]);
       std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
       if (!new_inst)
	 new_inst = build_inst(Op::ARRAY_GET_FLAG, array, addr);
     }
   else if (inst->op == Op::GET_MEM_FLAG_AS1)
     {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = bb2memory_flag_as1.at(bb);
       Inst *addr = translate.at(inst->args[0]);
       std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
       if (!new_inst)
	 new_inst = build_inst(Op::ARRAY_GET_FLAG, array, addr);
     }
   else if (inst->op == Op::GET_MEM_SIZE)
    {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = bb2memory_size.at(bb);
       Inst *id = translate.at(inst->args[0]);
       std::tie(new_inst, array) = simplify_array_access(array, id, cache);
       if (!new_inst)
	 new_inst = build_inst(Op::ARRAY_GET_SIZE, array, id);
    }
  else if (inst->op == Op::IS_CONST_MEM)
    {
      Inst *arg1 = translate.at(inst->args[0]);
      Inst *is_const = value_inst(0, 1);
      for (Inst *id : const_ids)
	{
	  is_const = build_inst(Op::OR, is_const, build_inst(Op::EQ, arg1, id));
	}
      new_inst = is_const;
    }
  else if (inst->op == Op::MEMORY)
    {
      // All uses of MEMORY should have been changed to constants.
      assert(inst->used_by.empty());

      uint32_t ptr_offset_bits = module->ptr_offset_bits;
      uint32_t ptr_id_bits = module->ptr_id_bits;
      uint64_t id = inst->args[0]->value();
      uint64_t size_val = inst->args[1]->value();
      Inst *mem_id = value_inst(id, ptr_id_bits);
      Inst *size = value_inst(size_val, ptr_offset_bits);
      Inst *size_array = bb2memory_size.at(bb);
      size_array = build_inst(Op::ARRAY_SET_SIZE, size_array, mem_id, size);
      bb2memory_size[bb] = size_array;

      uint32_t flags = inst->args[2]->value();
      if (flags & MEM_CONST)
	const_ids.push_back(translate.at(inst->args[0]));

      return;
    }
  else if (inst->op == Op::BR)
    {
      return;
    }
  else if (inst->op == Op::RET)
    {
      if (inst->nof_args > 0 &&
	  (role == Function_role::src || role == Function_role::tgt))
	{
	  Inst *arg1 = translate.at(inst->args[0]);
	  Inst *arg2;
	  if (inst->nof_args > 1)
	    arg2 = translate.at(inst->args[1]);
	  else
	    arg2 = value_inst(0, inst->args[0]->bitsize);
	  Op op = role == Function_role::src ? Op::SRC_RETVAL : Op::TGT_RETVAL;
	  build_inst(op, arg1, arg2);
	  if (role == Function_role::src)
	    {
	      src.retval = arg1;
	      src.retval_indef = arg2;
	    }
	  else
	    {
	      tgt.retval = arg1;
	      tgt.retval_indef = arg2;
	    }
	}
      return;
    }
  else if (inst->op == Op::ABORT)
    {
      Inst *arg1 = translate.at(inst->args[0]);
      Inst *arg2 = translate.at(inst->args[1]);
      if (!is_value_zero(arg1) || !is_value_zero(arg2))
	{
	  if (role == Function_role::src)
	    {
	      assert(!src.abort);
	      assert(!src.abort_san);
	      src.abort = arg1;
	      src.abort_san = arg2;
	      build_inst(Op::SRC_ABORT, arg1, arg2);
	    }
	  else if (role == Function_role::tgt)
	    {
	      assert(!tgt.abort);
	      assert(!tgt.abort_san);
	      tgt.abort = arg1;
	      tgt.abort_san = arg2;
	      build_inst(Op::TGT_ABORT, arg1, arg2);
	    }
	  else if (role == Function_role::ver)
	    {
	      assert(!tgt.abort);
	      assert(!tgt.abort_san);
	      tgt.abort = arg1;
	      tgt.abort_san = arg2;
	      build_inst(Op::VER_ABORT, arg1, arg2);
	    }
	}
      return;
    }
  else if (inst->op == Op::EXIT)
    {
      Inst *arg1 = translate.at(inst->args[0]);
      Inst *arg2 = translate.at(inst->args[1]);
      if (!is_value_zero(arg1))
	{
	  if (role == Function_role::src)
	    {
	      assert(!src.exit);
	      assert(!src.exit_val);
	      src.exit = arg1;
	      src.exit_val = arg2;
	      build_inst(Op::SRC_EXIT, arg1, arg2);
	    }
	  else if (role == Function_role::tgt)
	    {
	      assert(!tgt.exit);
	      assert(!tgt.exit_val);
	      tgt.exit = arg1;
	      tgt.exit_val = arg2;
	      build_inst(Op::TGT_EXIT, arg1, arg2);
	    }
	}
      return;
    }
  else if (inst->op == Op::GET_MEM_STATE)
    {
      Mem_state mem_state;
      mem_state.size = bb2memory_size[bb];
      mem_state.mem = bb2memory[bb];
      mem_state.indef = bb2memory_indef[bb];
      mem_state.indef_as1 = bb2memory_indef_as1[bb];
      mem_state.flag = bb2memory_flag[bb];
      mem_state.flag_as1 = bb2memory_flag_as1[bb];
      inst2mem_state[inst] = mem_state;
      return;
    }
  else if (inst->op == Op::SET_MEM_STATE)
    {
      Mem_state mem_state = inst2mem_state.at(inst->args[0]);
      bb2memory_size[bb] = mem_state.size;
      bb2memory[bb] = mem_state.mem;
      bb2memory_indef[bb] = mem_state.indef;
      bb2memory_indef_as1[bb] = mem_state.indef_as1;
      bb2memory_flag[bb] = mem_state.flag;
      bb2memory_flag_as1[bb] = mem_state.flag_as1;
      return;
    }
  else
    {
      assert(inst->op == Op::PRINT || inst->has_lhs());
      Inst_class iclass = inst->iclass();
      switch (iclass)
	{
	case Inst_class::mem_nullary:
	  new_inst = build_inst(inst->op);
	  break;
	case Inst_class::iunary:
	case Inst_class::funary:
	case Inst_class::reg_unary:
	  {
	    Inst *arg = translate.at(inst->args[0]);
	    new_inst = build_inst(inst->op, arg);
	  }
	  break;
	case Inst_class::icomparison:
	case Inst_class::fcomparison:
	case Inst_class::ibinary:
	case Inst_class::fbinary:
	case Inst_class::conv:
	case Inst_class::reg_binary:
	case Inst_class::solver_binary:
	  {
	    Inst *arg1 = translate.at(inst->args[0]);
	    Inst *arg2 = translate.at(inst->args[1]);
	    new_inst = build_inst(inst->op, arg1, arg2);
	  }
	  break;
	case Inst_class::ternary:
	  {
	    Inst *arg1 = translate.at(inst->args[0]);
	    Inst *arg2 = translate.at(inst->args[1]);
	    Inst *arg3 = translate.at(inst->args[2]);
	    new_inst = build_inst(inst->op, arg1, arg2, arg3);
	  }
	  break;
	default:
	  throw Not_implemented("Converter::convert: "s + inst->name());
	}
    }
  assert(new_inst);
  translate.insert({inst, new_inst});
}

void Converter::convert2(Inst *inst)
{
  Inst *new_inst = nullptr;
  if (inst->op == Op::VALUE)
    {
      new_inst = value_inst(inst->value(), inst->bitsize);
    }
  else if (inst->op == Op::PARAM
	   || inst->op == Op::PRINT
	   || inst->op == Op::SYMBOLIC)
    {
      Inst *arg1 = translate.at(inst->args[0]);
      Inst *arg2 = translate.at(inst->args[1]);
      new_inst = build_inst(inst->op, arg1, arg2);
    }
  else if (inst->op == Op::SRC_RETVAL)
    {
      Inst *retval = translate.at(inst->args[0]);
      Inst *retval_indef = translate.at(inst->args[1]);
      new_inst = build_inst(Op::SRC_RETVAL, retval, retval_indef);
      src.retval = retval;
      src.retval_indef = retval_indef;
    }
  else if (inst->op == Op::TGT_RETVAL)
    {
      Inst *retval = translate.at(inst->args[0]);
      Inst *retval_indef = translate.at(inst->args[1]);
      new_inst = build_inst(Op::TGT_RETVAL, retval, retval_indef);
      tgt.retval = retval;
      tgt.retval_indef = retval_indef;
    }
  else if (inst->op == Op::SRC_MEM)
    {
      Inst *memory = translate.at(inst->args[0]);
      Inst *memory_size = translate.at(inst->args[1]);
      Inst *memory_indef = translate.at(inst->args[2]);
      new_inst = build_inst(Op::SRC_MEM, memory, memory_size, memory_indef);
      src.memory = memory;
      src.memory_size = memory_size;
      src.memory_indef = memory_indef;
    }
  else if (inst->op == Op::TGT_MEM)
    {
      Inst *memory = translate.at(inst->args[0]);
      Inst *memory_size = translate.at(inst->args[1]);
      Inst *memory_indef = translate.at(inst->args[2]);
      new_inst = build_inst(Op::TGT_MEM, memory, memory_size, memory_indef);
      tgt.memory = memory;
      tgt.memory_size = memory_size;
      tgt.memory_indef = memory_indef;
    }
  else if (inst->op == Op::SRC_ABORT)
    {
      Inst *abort = translate.at(inst->args[0]);
      Inst *abort_san = translate.at(inst->args[1]);
      new_inst = build_inst(Op::SRC_ABORT, abort, abort_san);
      src.abort = abort;
      src.abort_san = abort_san;
    }
  else if (inst->op == Op::TGT_ABORT)
    {
      Inst *abort = translate.at(inst->args[0]);
      Inst *abort_san = translate.at(inst->args[1]);
      new_inst = build_inst(Op::TGT_ABORT, abort, abort_san);
      tgt.abort = abort;
      tgt.abort_san = abort_san;
    }
  else if (inst->op == Op::VER_ABORT)
    {
      Inst *abort = translate.at(inst->args[0]);
      Inst *abort_san = translate.at(inst->args[1]);
      new_inst = build_inst(Op::VER_ABORT, abort, abort_san);
      ver.abort = abort;
      ver.abort_san = abort_san;
    }
  else if (inst->op == Op::SRC_EXIT)
    {
      Inst *exit = translate.at(inst->args[0]);
      Inst *exit_val = translate.at(inst->args[1]);
      new_inst = build_inst(Op::SRC_EXIT, exit, exit_val);
      src.exit = exit;
      src.exit_val = exit_val;
    }
  else if (inst->op == Op::TGT_EXIT)
    {
      Inst *exit = translate.at(inst->args[0]);
      Inst *exit_val = translate.at(inst->args[1]);
      new_inst = build_inst(Op::TGT_EXIT, exit, exit_val);
      tgt.exit = exit;
      tgt.exit_val = exit_val;
    }
  else if (inst->op == Op::SRC_UB)
    {
      Inst *common_ub = translate.at(inst->args[0]);
      Inst *unique_ub = translate.at(inst->args[1]);
      new_inst = build_inst(Op::SRC_UB, common_ub, unique_ub);
      src.common_ub = common_ub;
      src.unique_ub = unique_ub;
    }
  else if (inst->op == Op::TGT_UB)
    {
      Inst *common_ub = translate.at(inst->args[0]);
      Inst *unique_ub = translate.at(inst->args[1]);
      new_inst = build_inst(Op::TGT_UB, common_ub, unique_ub);
      tgt.common_ub = common_ub;
      tgt.unique_ub = unique_ub;
    }
  else if (inst->op == Op::VER_UB)
    {
      Inst *ub_assume = translate.at(inst->args[0]);
      Inst *ub = translate.at(inst->args[1]);
      new_inst = build_inst(Op::VER_UB, ub_assume, ub);
      ver.ub_assume = ub_assume;
      ver.ub = ub;
    }
  else if (inst->op == Op::RET)
    {
      assert(inst->nof_args == 0);
      dest_bb->build_ret_inst();
      return;
    }
  else if (inst->op == Op::ARRAY_GET_FLAG
	   || inst->op == Op::ARRAY_GET_INDEF
	   || inst->op == Op::ARRAY_GET_SIZE
	   || inst->op == Op::ARRAY_LOAD)
    {
       std::map<Inst *, std::pair<Inst *, Inst *>> cache;
       Inst *array = translate.at(inst->args[0]);
       Inst *addr = translate.at(inst->args[1]);
       std::tie(new_inst, array) = simplify_array_access(array, addr, cache);
       if (!new_inst)
	 new_inst = build_inst(inst->op, array, addr);
    }
  else
    {
      Inst_class iclass = inst->iclass();
      switch (iclass)
	{
	case Inst_class::mem_nullary:
	  new_inst = build_inst(inst->op);
	  break;
	case Inst_class::iunary:
	case Inst_class::funary:
	case Inst_class::reg_unary:
	  {
	    Inst *arg = translate.at(inst->args[0]);
	    new_inst = build_inst(inst->op, arg);
	  }
	  break;
	case Inst_class::icomparison:
	case Inst_class::fcomparison:
	case Inst_class::ibinary:
	case Inst_class::fbinary:
	case Inst_class::conv:
	case Inst_class::reg_binary:
	  {
	    Inst *arg1 = translate.at(inst->args[0]);
	    Inst *arg2 = translate.at(inst->args[1]);
	    new_inst = build_inst(inst->op, arg1, arg2);
	  }
	  break;
	case Inst_class::ternary:
	  {
	    Inst *arg1 = translate.at(inst->args[0]);
	    Inst *arg2 = translate.at(inst->args[1]);
	    Inst *arg3 = translate.at(inst->args[2]);
	    new_inst = build_inst(inst->op, arg1, arg2, arg3);
	  }
	  break;
	default:
	  throw Not_implemented("Converter::convert2: "s + inst->name());
	}
    }
  assert(new_inst);
  translate.insert({inst, new_inst});
}

void Converter::convert_function(Function *func, Function_role role)
{
  calculate_dominance(func);

  // Create true and false to give them canonical order when sorted by ID.
  value_inst(0, 1);
  value_inst(1, 1);

  for (auto bb : func->bbs)
    {
      if (bb == func->bbs[0])
	{
	  bb2cond.insert({bb, value_inst(1, 1)});
	  bb2memory.insert({bb, memory});
	  bb2memory_size.insert({bb, memory_size});
	  bb2memory_flag.insert({bb, memory_flag});
	  bb2memory_indef.insert({bb, memory_indef});

	  bb2memory_as1.insert({bb, memory});
	  bb2memory_flag_as1.insert({bb, memory_flag});
	  bb2memory_indef_as1.insert({bb, memory_indef});
	}
      else
	{
	  generate_bb2cond(bb);
	  build_mem_state(bb, bb2memory);
	  build_mem_state(bb, bb2memory_size);
	  build_mem_state(bb, bb2memory_flag);
	  build_mem_state(bb, bb2memory_indef);

	  build_mem_state(bb, bb2memory_as1);
	  build_mem_state(bb, bb2memory_flag_as1);
	  build_mem_state(bb, bb2memory_indef_as1);
	}

      for (auto phi : bb->phis)
	{
	  auto pred2inst =
	    [this, phi](Basic_block *pred)
	    {
	      return translate.at(phi->get_phi_arg(pred));
	    };

	  Inst *phi_inst = build_phi_ite(bb, pred2inst);
	  translate.insert({phi, phi_inst});
	}

      for (Inst *inst = bb->first_inst; inst; inst = inst->next)
	{
	  convert(bb, inst, role);
	}
    }

  if (role == Function_role::src)
    src_bbcond2ub = prepare_ub(func);
  else if (role == Function_role::tgt)
    {
      tgt_bbcond2ub = prepare_ub(func);
      has_tgt = true;
    }
  else if (role == Function_role::ver)
    {
      ver_bbcond2ub = prepare_ub(func);
      ver_bbcond2ub_assume = prepare_ub_assume(func);
    }

  Basic_block *exit_block = func->bbs.back();
  Inst *memory = bb2memory.at(exit_block);
  Inst *memory_size = bb2memory_size.at(exit_block);
  Inst *memory_indef = bb2memory_indef.at(exit_block);
  {
    std::map<Inst *, Inst *> cache;
    memory = strip_local_mem(memory, cache);
  }
  {
    std::map<Inst *, Inst *> cache;
    memory_size = strip_local_mem(memory_size, cache);
  }
  {
    std::map<Inst *, Inst *> cache;
    memory_indef = strip_local_mem(memory_indef, cache);
  }

  if (role == Function_role::src || role == Function_role::tgt)
    {
      Op mem_op = role == Function_role::src ? Op::SRC_MEM : Op::TGT_MEM;
      build_inst(mem_op, memory, memory_size, memory_indef);
      if (role == Function_role::src)
	{
	  src.memory = memory;
	  src.memory_size = memory_size;
	  src.memory_indef = memory_indef;
	}
      else
	{
	  tgt.memory = memory;
	  tgt.memory_size = memory_size;
	  tgt.memory_indef = memory_indef;
	}
    }

  // Dominance information can be extensive for large functions, and it is
  // no longer needed.
  clear_dominance(func);

  // Clear the arrays. This is needed for check_refine to get a clean slate
  // when converting the second function. But it also reduces memory usage
  // for the other use cases.
  bb2cond.clear();
  bb2ub.clear();
  bb2ub_assume.clear();
  bb2memory.clear();
  bb2memory_size.clear();
  bb2memory_flag.clear();
  bb2memory_indef.clear();
  bb2memory_as1.clear();
  bb2memory_flag_as1.clear();
  bb2memory_indef_as1.clear();
  const_ids.clear();
  translate.clear();
}

bool Converter::reprocess_dest_func()
{
  assert(dest_func->bbs.size() == 1);

  src.clear();
  tgt.clear();

  Function *old_dest_func = dest_func;

  bool modified = ite_elim(old_dest_func);
  vrp(old_dest_func);
  reduce_bitsize(old_dest_func);

  dest_func = module->build_function("check");
  dest_bb = dest_func->build_bb();

  // Create true and false to give them canonical order when sorted by ID.
  value_inst(0, 1);
  value_inst(1, 1);

  for (Inst *inst = old_dest_func->bbs[0]->first_inst; inst; inst = inst->next)
    {
      convert2(inst);
    }

  translate.clear();
  cse.clear();
  canonicalized_and.clear();
  canonicalized_or.clear();
  destroy_function(old_dest_func);

  dead_code_elimination(dest_func);
  dest_func->canonicalize();

  return modified;
}

void Converter::finalize()
{
  generate_ub();

  dest_bb->build_ret_inst();

  dead_code_elimination(dest_func);
  dest_func->canonicalize();

  src_bbcond2ub.clear();
  tgt_bbcond2ub.clear();
  cse.clear();
  canonicalized_and.clear();
  canonicalized_or.clear();

  if (run_simplify_inst)
    {
      bool modified;
      do {
	if (!need_checking(src, tgt))
	  break;
	modified = reprocess_dest_func();
      } while (modified);
    }
}

void Converter::verify_finalize()
{
  verify_generate_ub();

  dest_bb->build_ret_inst();

  dead_code_elimination(dest_func);
  dest_func->canonicalize();

  src_bbcond2ub.clear();
  tgt_bbcond2ub.clear();
  cse.clear();

  if (run_simplify_inst)
    {
      bool modified;
      do {
	modified = reprocess_dest_func();
      } while (modified);
    }
}

bool identical(Inst *inst1, Inst *inst2)
{
  if (inst1->op != inst2->op)
    return false;
  if (inst1->bitsize != inst2->bitsize)
    return false;
  if (inst1->nof_args != inst2->nof_args)
    return false;
  if (inst1->is_commutative())
    {
      // Some passes, like ccp, may perform pointless argument swaps.
      assert(inst1->nof_args == 2);
      int nbr1_0 = inst1->args[0]->id;
      int nbr1_1 = inst1->args[1]->id;
      int nbr2_0 = inst2->args[0]->id;
      int nbr2_1 = inst2->args[1]->id;
      if (!((nbr1_0 == nbr2_0 && nbr1_1 == nbr2_1)
	    || (nbr1_0 == nbr2_1 && nbr1_1 == nbr2_0)))
	return false;
    }
  else
    for (size_t i = 0; i < inst1->nof_args; i++)
      {
	if (inst1->args[i]->id != inst2->args[i]->id)
	  return false;
      }

  // The normal instructions are fully checked by the preceding code,
  // but instructions of class "special" require additional checks.
  switch (inst1->op)
    {
    case Op::BR:
      if (inst1->nof_args == 0)
	{
	  if (inst1->u.br1.dest_bb->id != inst2->u.br1.dest_bb->id)
	    return false;
	}
      else
	{
	  if (inst1->u.br3.true_bb->id != inst2->u.br3.true_bb->id)
	    return false;
	  if (inst1->u.br3.false_bb->id != inst2->u.br3.false_bb->id)
	    return false;
	}
      break;
    case Op::PHI:
      if (inst1->phi_args.size() != inst2->phi_args.size())
	return false;
      for (size_t i = 0; i < inst1->phi_args.size(); i++)
	{
	  Phi_arg arg1 = inst1->phi_args[i];
	  Phi_arg arg2 = inst2->phi_args[i];
	  if (arg1.inst->id != arg2.inst->id)
	    return false;
	  if (arg1.bb->id != arg2.bb->id)
	    return false;
	}
      break;
    case Op::RET:
      // This is already checked by the argument check above.
      break;
    case Op::VALUE:
      if (inst1->value() != inst2->value())
	return false;
      break;
    default:
      // If this is an instruction of class "special", then there is a missing
      // case in this switch statement.
      assert(inst1->iclass() != Inst_class::special);
      break;
    }

  return true;
}

} // end anonymous namespace

bool identical(Function *func1, Function *func2)
{
  if (func1->bbs.size() != func2->bbs.size())
    return false;

  for (size_t i = 0; i < func1->bbs.size(); i++)
    {
      Basic_block *bb1 = func1->bbs[i];
      Basic_block *bb2 = func2->bbs[i];
      if (bb1->phis.size() != bb2->phis.size())
	return false;
      for (size_t j = 0; j < bb1->phis.size(); j++)
	{
	  Inst *phi1 = bb1->phis[j];
	  Inst *phi2 = bb2->phis[j];
	  if (!identical(phi1, phi2))
	    return false;
	}
      Inst *inst1 = bb1->first_inst;
      Inst *inst2 = bb2->first_inst;
      while (inst1 && inst2)
	{
	  if (!identical(inst1, inst2))
	    return false;
	  inst1 = inst1->next;
	  inst2 = inst2->next;
	}
      if (inst1 || inst2)
	return false;
    }

  return true;
}

Solver_result check_refine(Module *module, bool run_simplify_inst)
{
  assert(module->functions.size() == 2);
  Function *src = module->functions[0];
  Function *tgt = module->functions[1];
  if (src->name != "src")
    std::swap(src, tgt);
  assert(src->name == "src" && tgt->name == "tgt");

  src->canonicalize();
  tgt->canonicalize();
  if (identical(src, tgt))
    {
      if (config.verbose > 0)
	fprintf(stderr, "SMTGCC: src and tgt are identical\n");
      return {};
    }

  if (config.verbose > 1)
    module->print(stderr);

  Converter converter(module, run_simplify_inst);
  converter.convert_function(src, Function_role::src);
  converter.convert_function(tgt, Function_role::tgt);
  converter.finalize();

  if (config.verbose > 1)
    converter.module->print(stderr);

  if (!need_checking(converter.src, converter.tgt))
    {
      if (config.verbose > 0)
	fprintf(stderr, "SMTGCC: No checking is needed\n");
      return {};
    }

  Cache cache(converter.dest_func);
  if (std::optional<Solver_result> result_cache = cache.get())
    {
      if (config.verbose > 0)
	fprintf(stderr, "SMTGCC: Using cached result\n");
      return *result_cache;
    }

  if (config.smt_solver == SmtSolver::none)
    {
      if (config.verbose > 0)
	fprintf(stderr,
		"SMTGCC: No checking done (SMTGCC_SMT_SOLVER is none)\n");
      return {};
    }

  Solver_result result = {Result_status::correct, {}};
  struct SStats stats;
  if (config.smt_solver == SmtSolver::z3)
    std::tie(stats, result) = check_refine_z3(converter.dest_func);
  else if (config.smt_solver == SmtSolver::bitwuzla)
    std::tie(stats, result) = check_refine_bitwuzla(converter.dest_func);
  else
    std::tie(stats, result) = check_refine_cvc5(converter.dest_func);

  cache.set(result);

  if (config.verbose > 0)
    {
      if (!stats.skipped)
	{
	  fprintf(stderr, "SMTGCC: time: ");
	  for (int i = 0; i < 4; i++)
	    {
	      fprintf(stderr, "%s%" PRIu64, i ? "," : "", stats.time[i]);
	    }
	  fprintf(stderr, "\n");
	}
    }

  return result;
}

Solver_result verify(Function *func, bool run_simplify_inst)
{
  func->canonicalize();
  if (config.verbose > 1)
    func->print(stderr);

  Converter converter(func->module, run_simplify_inst);
  converter.convert_function(func, Function_role::ver);
  converter.verify_finalize();

  if (config.verbose > 1)
    converter.module->print(stderr);

  if (!need_verifying(converter.ver))
    {
      if (config.verbose > 0)
	fprintf(stderr, "SMTGCC: No verifying is needed\n");
      return {};
    }

  Cache cache(converter.dest_func);
  if (std::optional<Solver_result> result_cache = cache.get())
    {
      if (config.verbose > 0)
	fprintf(stderr, "SMTGCC: Using cached result\n");
      return *result_cache;
    }

  if (config.smt_solver == SmtSolver::none)
    {
      if (config.verbose > 0)
	fprintf(stderr,
		"SMTGCC: No checking done (SMTGCC_SMT_SOLVER is none)\n");
      return {};
    }

  Solver_result result = {Result_status::correct, {}};
  struct SStats stats;
  if (config.smt_solver == SmtSolver::z3)
    throw Not_implemented("verify for Z3");
  else if (config.smt_solver == SmtSolver::bitwuzla)
    std::tie(stats, result) = verify_bitwuzla(converter.dest_func);
  else
    throw Not_implemented("verify for cvc5");

  cache.set(result);

  if (config.verbose > 0)
    {
      if (!stats.skipped)
	{
	  fprintf(stderr, "SMTGCC: time: ");
	  for (int i = 0; i < 4; i++)
	    {
	      fprintf(stderr, "%s%" PRIu64, i ? "," : "", stats.time[i]);
	    }
	  fprintf(stderr, "\n");
	}
    }

  return result;
}

void convert(Module *module)
{
  assert(module->functions.size() == 2);
  Function *src = module->functions[0];
  Function *tgt = module->functions[1];
  if (src->name != "src")
    std::swap(src, tgt);
  assert(src->name == "src" && tgt->name == "tgt");

  Converter converter(module);
  converter.convert_function(src, Function_role::src);
  converter.convert_function(tgt, Function_role::tgt);
  converter.finalize();

  destroy_function(module->functions[1]);
  destroy_function(module->functions[0]);
  converter.dest_func->clone(module);
}

} // end namespace smtgcc

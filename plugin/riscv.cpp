#include "gcc-plugin.h"
#include "tree.h"
#include "gimple.h"
#include "ssa.h"
#include "attribs.h"

#include <cassert>

#include "gimple_conv.h"

using namespace smtgcc;

namespace {

const int stack_size = 1024 * 100;

struct Regs
{
  Inst *regs[2] = {nullptr, nullptr};
  Inst *fregs[2] = {nullptr, nullptr};
};

Inst *pad_to_freg_size(riscv_state *rstate, Inst *inst)
{
  assert(inst->bitsize <= rstate->freg_bitsize);
  if (inst->bitsize < rstate->freg_bitsize)
    {
      uint32_t padding_bitsize = rstate->freg_bitsize - inst->bitsize;
      Inst *m1 = inst->bb->value_m1_inst(padding_bitsize);
      inst = inst->bb->build_inst(Op::CONCAT, m1, inst);
    }
  return inst;
}

Inst *pad_to_reg_size(riscv_state *rstate, Inst *inst, tree type)
{
  assert(inst->bitsize <= rstate->reg_bitsize);
  if (inst->bitsize < rstate->reg_bitsize)
    {
      if (INTEGRAL_TYPE_P(type) && TYPE_UNSIGNED(type))
	inst = inst->bb->build_inst(Op::ZEXT, inst, rstate->reg_bitsize);
      else
	inst = inst->bb->build_inst(Op::SEXT, inst, rstate->reg_bitsize);
    }
  return inst;
}

struct struct_elem {
  tree fld;
  uint64_t bit_offset;
};

bool flatten_type(riscv_state *rstate, tree type, std::vector<struct_elem>& elems, int& nof_r, int& nof_f, uint64_t bitoffset)
{
  if (TREE_CODE(type) == RECORD_TYPE)
    {
      for (tree fld = TYPE_FIELDS(type); fld; fld = DECL_CHAIN(fld))
	{
	  if (TREE_CODE(fld) != FIELD_DECL)
	    continue;
	  type = TREE_TYPE(fld);
	  if (!TYPE_SIZE(type))
	    return false;
	  uint64_t bitsize = bitsize_for_type(type);
	  if (bitsize == 0)
	    continue;
	  uint64_t off = get_int_cst_val(DECL_FIELD_OFFSET(fld));
	  uint64_t bitoff = get_int_cst_val(DECL_FIELD_BIT_OFFSET(fld));
	  uint64_t fld_bitoffset = 8 * off + bitoff + bitoffset;
	  if (!flatten_type(rstate, type, elems, nof_r, nof_f, fld_bitoffset))
	    return false;
	}
    }
  else
    {
      uint64_t bitsize = bitsize_for_type(type);
      if (SCALAR_FLOAT_TYPE_P(type) && bitsize <= rstate->freg_bitsize)
	{
	  elems.push_back({type, bitoffset});
	  nof_f++;
	}
      else if (COMPLEX_FLOAT_TYPE_P(type) &&
	       bitsize <= 2 * rstate->freg_bitsize)
	{
	  elems.push_back({type, bitoffset});
	  nof_f += 2;
	}
      else if (INTEGRAL_TYPE_P(type) && bitsize <= rstate->reg_bitsize)
	{
	  elems.push_back({type, bitoffset});
	  nof_r++;
	}
      else if (TREE_CODE(type) == ARRAY_TYPE)
	{
	  tree elem_type = TREE_TYPE(type);
	  uint64_t elem_bitsize = bitsize_for_type(elem_type);
	  if (elem_bitsize == 0)
	    {
	      // Arrays of zero-sized elements are ignored.
	      return true;
	    }
	  tree domain = TYPE_DOMAIN(type);
	  if (!domain)
	    return false;
	  tree min = TYPE_MIN_VALUE(domain);
	  tree max = TYPE_MAX_VALUE(domain);
	  if (!max)
	    return false;
	  uint64_t nof_elem = get_int_cst_val(max) - get_int_cst_val(min) + 1;
	  if (nof_elem != 1 && nof_elem != 2)
	    return false;
	  // Arrays of 1 or 2 elements are treated as a structure with one or
	  // two elements.
	  if (!flatten_type(rstate, elem_type, elems, nof_r, nof_f, bitoffset))
	    return false;
	  if (nof_elem == 2)
	    {
	      if (!flatten_type(rstate, elem_type, elems, nof_r, nof_f,
				bitoffset + elem_bitsize))
		return false;
	    }
	}
      else
	return false;
    }
  return true;
}

// Flatten structure fields as described in the hardware floating-point
// calling convention.
// Returns false if the structure cannot be handled by the calling convention
// (and therefore must fall back to the integer calling convention).
bool flatten_struct(riscv_state *rstate, tree type, std::vector<struct_elem>& elems, int& nof_r, int& nof_f)
{
  if (!flatten_type(rstate, type, elems, nof_r, nof_f, 0))
    return false;

  if (nof_f == 0)
    return false;
  if (nof_r + nof_f > 2)
    return false;

  return true;
}

// Determines if the structure can be handled by the hardware floating-point
// calling convention, and in that case, splits the structure into
// instructions for each register the structure will be passed in.
std::optional<Regs> regs_for_fp_struct(riscv_state *rstate, Inst *value, tree struct_type, int nof_available_fpregs)
{
  std::vector<struct_elem> elems;
  int nof_r = 0;
  int nof_f = 0;
  if (!flatten_struct(rstate, struct_type, elems, nof_r, nof_f))
    return {};

  Basic_block *bb = value->bb;
  Regs regs;
  int reg_nbr = 0;
  int freg_nbr = 0;
  for (auto [type, bitoffset] : elems)
    {
      uint64_t low_val = bitoffset;
      uint64_t high_val = low_val + bitsize_for_type(type) - 1;
      Inst *inst = bb->build_inst(Op::EXTRACT, value, high_val, low_val);
      if (SCALAR_FLOAT_TYPE_P(type))
	{
	  assert(freg_nbr < 2);
	  regs.fregs[freg_nbr++] = pad_to_freg_size(rstate, inst);
	}
      else if (COMPLEX_FLOAT_TYPE_P(type))
	{
	  assert(freg_nbr == 0);
	  uint64_t elt_bitsize = value->bitsize / 2;
	  assert(elt_bitsize == 16 || elt_bitsize == 32 || elt_bitsize == 64);
	  Inst *reg_value = bb->build_trunc(value, elt_bitsize);
	  regs.fregs[freg_nbr++] = pad_to_freg_size(rstate, reg_value);
	  Inst *high = bb->value_inst(value->bitsize - 1, 32);
	  Inst *low = bb->value_inst(elt_bitsize, 32);
	  reg_value = bb->build_inst(Op::EXTRACT, value, high, low);
	  regs.fregs[freg_nbr++] = pad_to_freg_size(rstate, reg_value);
	}
      else if (INTEGRAL_TYPE_P(type))
	{
	  assert(reg_nbr < 2);
	  regs.regs[reg_nbr++] = pad_to_reg_size(rstate, inst, type);
	}
      else
	assert(0);
    }

  if (nof_available_fpregs < freg_nbr)
    return {};

  return regs;
}

// Determines if the value can be passed in registers, and in that case,
// splits the structure into instructions for each register the structure
// will be passed in.
std::optional<Regs> regs_for_value(riscv_state *rstate, Inst *value, tree type, int nof_available_fpregs)
{
  Basic_block *bb = value->bb;

  // Handle the hardware floating-point calling convention.
  if (nof_available_fpregs > 0)
    {
      if (COMPLEX_FLOAT_TYPE_P(type)
	  && value->bitsize <= 2 * rstate->freg_bitsize
	  && nof_available_fpregs > 1)
	{
	  Regs regs;
	  uint64_t elt_bitsize = value->bitsize / 2;
	  assert(elt_bitsize == 16 || elt_bitsize == 32 || elt_bitsize == 64);
	  Inst *reg_value = bb->build_trunc(value, elt_bitsize);
	  regs.fregs[0] = pad_to_freg_size(rstate, reg_value);
	  Inst *high = bb->value_inst(value->bitsize - 1, 32);
	  Inst *low = bb->value_inst(elt_bitsize, 32);
	  reg_value = bb->build_inst(Op::EXTRACT, value, high, low);
	  regs.fregs[1] = pad_to_freg_size(rstate, reg_value);
	  return regs;
	}
      if (SCALAR_FLOAT_TYPE_P(type) && value->bitsize <= rstate->freg_bitsize)
	{
	  Regs regs;
	  regs.fregs[0] = pad_to_freg_size(rstate, value);
	  return regs;
	}
      if (TREE_CODE(type) == RECORD_TYPE)
	{
	  std::optional<Regs> res =
	    regs_for_fp_struct(rstate, value, type, nof_available_fpregs);
	  if (res)
	    return res;
	}
    }

  // Handle the integer calling convention.
  if (value->bitsize <= 2 * rstate->reg_bitsize)
    {
      // Pad it out to a multiple of the register size.
      uint32_t num_regs = value->bitsize <= rstate->reg_bitsize ? 1 : 2;
      if (value->bitsize < rstate->reg_bitsize * num_regs)
	{
	  bool is_unsigned = INTEGRAL_TYPE_P(type) && TYPE_UNSIGNED(type);
	  Inst *bs_inst =
	    bb->value_inst(rstate->reg_bitsize * num_regs, 32);
	  if (is_unsigned && value->bitsize != 32)
	    value = bb->build_inst(Op::ZEXT, value, bs_inst);
	  else
	    value = bb->build_inst(Op::SEXT, value, bs_inst);
	}

      Regs regs;
      regs.regs[0] = bb->build_trunc(value, rstate->reg_bitsize);
      if (num_regs > 1)
	{
	  Inst *high = bb->value_inst(value->bitsize - 1, 32);
	  Inst *low = bb->value_inst(rstate->reg_bitsize, 32);
	  regs.regs[1] = bb->build_inst(Op::EXTRACT, value, high, low);
	}
      return regs;
    }

  return {};
}

void build_return(riscv_state *rstate, Function *src_func, function *fun, uint32_t *reg_nbr)
{
  Function *tgt = rstate->module->functions[1];
  Basic_block *exit_bb = rstate->exit_bb;
  Basic_block *src_last_bb = src_func->bbs.back();
  assert(src_last_bb->last_inst->op == Op::RET);
  if (src_last_bb->last_inst->nof_args == 0)
    {
      exit_bb->build_ret_inst();
      return;
    }
  tree ret_type = TREE_TYPE(DECL_RESULT(fun->decl));
  uint64_t ret_bitsize = src_last_bb->last_inst->args[0]->bitsize;
  Inst *retval_phi = exit_bb->build_phi_inst(ret_bitsize);
  exit_bb->build_ret_inst(retval_phi);
  Inst *abort_retval = rstate->abort_bb->value_inst(0, ret_bitsize);
  retval_phi->add_phi_arg(abort_retval, rstate->abort_bb);

  Basic_block *bb = rstate->return_bb;

  if (lookup_attribute("RVV sizeless type", TYPE_ATTRIBUTES(ret_type)))
    throw Not_implemented("riscv: returning RVV sizeless type");

  // Handle the hardware floating-point calling convention.
  std::vector<struct_elem> elems;
  int nof_r = 0;
  int nof_f = 0;
  if (TREE_CODE(ret_type) == RECORD_TYPE
      && flatten_struct(rstate, ret_type, elems, nof_r, nof_f))
    {
      uint32_t reg_nbr = RiscvRegIdx::x10;
      uint32_t freg_nbr = RiscvRegIdx::f10;
      Inst *retval = nullptr;
      for (auto [type, bitoffset] : elems)
	{
	  uint64_t type_bitsize = bitsize_for_type(type);
	  Inst *value = nullptr;
	  if (SCALAR_FLOAT_TYPE_P(type))
	    value = bb->build_inst(Op::READ, rstate->registers[freg_nbr++]);
	  else if (INTEGRAL_TYPE_P(type))
	    value = bb->build_inst(Op::READ, rstate->registers[reg_nbr++]);
	  else if (COMPLEX_FLOAT_TYPE_P(type))
	    {
	      assert(elems.size() == 1);
	      uint64_t elt_bitsize = type_bitsize / 2;
	      assert(elt_bitsize == 16
		     || elt_bitsize == 32
		     || elt_bitsize == 64);
	      Inst *real =
		bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::f10]);
	      real = bb->build_trunc(real, elt_bitsize);
	      Inst *imag =
		bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::f11]);
	      imag = bb->build_trunc(imag, elt_bitsize);
	      value = bb->build_inst(Op::CONCAT, imag, real);
	      retval_phi->add_phi_arg(value, rstate->return_bb);
	      return;
	    }
	  if (bitoffset > 0 && (!retval || retval->bitsize < bitoffset))
	    {
	      uint64_t nof_pad =
		retval ? bitoffset - retval->bitsize : bitoffset;
	      Inst *pad = bb->value_inst(0, nof_pad);
	      if (retval)
		retval = bb->build_inst(Op::CONCAT, pad, retval);
	      else
		retval = pad;
	    }
	  value = bb->build_trunc(value, type_bitsize);
	  if (retval)
	    retval = bb->build_inst(Op::CONCAT, value, retval);
	  else
	    retval = value;
	}
      if (retval->bitsize != ret_bitsize)
	{
	  Inst *pad = bb->value_inst(0, ret_bitsize - retval->bitsize);
	  retval = bb->build_inst(Op::CONCAT, pad, retval);
	}
      retval_phi->add_phi_arg(retval, rstate->return_bb);
      return;
    }
  if (COMPLEX_FLOAT_TYPE_P(ret_type)
      && ret_bitsize <= 2 * rstate->freg_bitsize)
    {
      uint64_t elt_bitsize = ret_bitsize / 2;
      assert(elt_bitsize == 16 || elt_bitsize == 32 || elt_bitsize == 64);
      Inst *real =
	bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::f10]);
      real = bb->build_trunc(real, elt_bitsize);
      Inst *imag =
	bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::f11]);
      imag = bb->build_trunc(imag, elt_bitsize);
      Inst *retval = bb->build_inst(Op::CONCAT, imag, real);
      retval_phi->add_phi_arg(retval, rstate->return_bb);
      return;
    }
  if (SCALAR_FLOAT_TYPE_P(ret_type) && ret_bitsize <= rstate->freg_bitsize)
    {
      Inst *retval =
	bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::f10]);
      if (ret_bitsize < retval->bitsize)
	retval = bb->build_trunc(retval, ret_bitsize);
      retval_phi->add_phi_arg(retval, rstate->return_bb);
      return;
    }

  // Handle the integer calling convention.
  if (ret_bitsize <= 2 * rstate->reg_bitsize)
    {
      Inst *retval =
	bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::x10]);
      if (retval->bitsize < ret_bitsize)
	{
	  Inst *inst =
	    bb->build_inst(Op::READ, rstate->registers[RiscvRegIdx::x11]);
	  retval = bb->build_inst(Op::CONCAT, inst, retval);
	}
      if (ret_bitsize < retval->bitsize)
	retval = bb->build_trunc(retval, ret_bitsize);
      retval_phi->add_phi_arg(retval, rstate->return_bb);
    }
  else
    {
      uint64_t size = (ret_bitsize + 7) / 8;
      Inst *id = rstate->next_local_mem_id();
      Inst *mem_size = tgt->value_inst(size, tgt->module->ptr_offset_bits);
      Inst *flags = tgt->value_inst(0, 32);

      Basic_block *entry_bb = rstate->entry_bb;
      Inst *ret_mem =
	entry_bb->build_inst(Op::MEMORY, id, mem_size, flags);
      Inst *reg = rstate->registers[(*reg_nbr)++];
      entry_bb->build_inst(Op::WRITE, reg, ret_mem);

      // Generate the return value from the value returned in memory.
      Inst *retval = 0;
      for (uint64_t i = 0; i < size; i++)
	{
	  Inst *offset = bb->value_inst(i, ret_mem->bitsize);
	  Inst *ptr = bb->build_inst(Op::ADD, ret_mem, offset);
	  Inst *data_byte = bb->build_inst(Op::LOAD, ptr);
	  if (retval)
	    retval = bb->build_inst(Op::CONCAT, data_byte, retval);
	  else
	    retval = data_byte;
	}
      if (ret_bitsize < retval->bitsize)
	retval = bb->build_trunc(retval, ret_bitsize);
      retval_phi->add_phi_arg(retval, rstate->return_bb);
    }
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

Inst *param_in_mem(Basic_block *bb, riscv_state& rstate, Inst *value)
{
  assert((value->bitsize & 7) == 0);
  Module *module = rstate.module;
  Inst *id = rstate.next_local_mem_id();
  Inst *mem_size = bb->value_inst(value->bitsize / 8, module->ptr_offset_bits);
  Inst *mem_flags = bb->value_inst(0, 32);
  Inst *mem = bb->build_inst(Op::MEMORY, id, mem_size, mem_flags);
  for (uint64_t i = 0; i < value->bitsize / 8; i++)
    {
      Inst *offset = bb->value_inst(i, mem->bitsize);
      Inst *addr = bb->build_inst(Op::ADD, mem, offset);
      Inst *data_byte = extract_vec_elem(bb, value, 8, i);
      bb->build_inst(Op::STORE, addr, data_byte);
    }
  return mem;
}

} // end anonymous namespace

riscv_state setup_riscv_function(CommonState *state, Function *src_func, function *fun)
{
  Module *module = src_func->module;

  riscv_state rstate;
  rstate.reg_bitsize = TARGET_64BIT ? 64 : 32;
  rstate.freg_bitsize = 64;
  rstate.vreg_bitsize = 128;
  rstate.module = module;
  rstate.memory_objects = state->memory_objects;
  rstate.func_name = IDENTIFIER_POINTER(DECL_ASSEMBLER_NAME(fun->decl));
  rstate.file_name = DECL_SOURCE_FILE(fun->decl);
  rstate.symbolic_id = state->symbolic_id;

  Function *tgt = module->build_function("tgt");
  rstate.entry_bb = tgt->build_bb();
  rstate.exit_bb = tgt->build_bb();
  rstate.return_bb = tgt->build_bb();
  rstate.return_bb->build_br_inst(rstate.exit_bb);
  rstate.abort_bb = tgt->build_bb();
  rstate.abort_bb->build_br_inst(rstate.exit_bb);

  assert(module->functions.size() == 2);
  Basic_block *bb = rstate.entry_bb;

  // Registers x0-x31.
  for (int i = 0; i < 32; i++)
    {
      Inst *reg = bb->build_inst(Op::REGISTER, rstate.reg_bitsize);
      rstate.registers.push_back(reg);
    }

  // Registers f0-f31.
  for (int i = 0; i < 32; i++)
    {
      Inst *reg = bb->build_inst(Op::REGISTER, rstate.freg_bitsize);
      rstate.registers.push_back(reg);
    }

  // Registers v0-v31.
  for (int i = 0; i < 32; i++)
    {
      Inst *reg = bb->build_inst(Op::REGISTER, rstate.vreg_bitsize);
      rstate.registers.push_back(reg);
    }

  // vtype
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, 3));

  // vl
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, rstate.reg_bitsize));

  // Pseudo registers tracking abort/exit
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, 1));
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, 1));
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, 1));
  rstate.registers.push_back(bb->build_inst(Op::REGISTER, 32));

  // Create MEMORY instructions for the global variables we saw in the
  // GIMPLE IR.
  for (const auto& mem_obj : rstate.memory_objects)
    {
      Inst *id = bb->value_inst(mem_obj.id, module->ptr_id_bits);
      Inst *size = bb->value_inst(mem_obj.size, module->ptr_offset_bits);
      Inst *flags = bb->value_inst(mem_obj.flags, 32);
      Inst *mem = bb->build_inst(Op::MEMORY, id, size, flags);
      rstate.sym_name2mem.insert({mem_obj.sym_name, mem});
    }

  // Set up the stack.
  rstate.id_local = state->id_local;
  rstate.max_id_local = state->max_id_local;
  assert(stack_size < (((uint64_t)1) << module->ptr_offset_bits));
  Inst *id = rstate.next_local_mem_id();
  Inst *mem_size = bb->value_inst(stack_size, module->ptr_offset_bits);
  Inst *flags = bb->value_inst(0, 32);
  Inst *stack = bb->build_inst(Op::MEMORY, id, mem_size, flags);
  Inst *size = bb->value_inst(stack_size, stack->bitsize);
  stack = bb->build_inst(Op::ADD, stack, size);
  bb->build_inst(Op::WRITE, rstate.registers[RiscvRegIdx::x2], stack);

  uint32_t reg_nbr = RiscvRegIdx::x10;
  uint32_t freg_nbr = RiscvRegIdx::f10;

  tree attr = TYPE_ATTRIBUTES(TREE_TYPE(fun->decl));
  if (lookup_attribute("vls_cc", attr)
      || lookup_attribute ("riscv_vls_cc", attr))
    throw Not_implemented("riscv: vls_cc attributes");

  build_return(&rstate, src_func, fun, &reg_nbr);

  // Set up the PARAM instructions and copy the result to the correct
  // register or memory as required by the ABI.
  int param_number = 0;
  std::vector<Inst*> stack_values;
  for (tree decl = DECL_ARGUMENTS(fun->decl); decl; decl = DECL_CHAIN(decl))
    {
      uint32_t bitsize = bitsize_for_type(TREE_TYPE(decl));
      if (bitsize <= 0)
	throw Not_implemented("Parameter size == 0");

      Inst *param_nbr = bb->value_inst(param_number, 32);
      Inst *param_bitsize = bb->value_inst(bitsize, 32);
      Inst *param = bb->build_inst(Op::PARAM, param_nbr, param_bitsize);

      tree type = TREE_TYPE(decl);
      if (param_number == 0
	  && !strcmp(IDENTIFIER_POINTER(DECL_NAME(fun->decl)), "__ct_base "))
	{
	  // TODO: The "this" pointer in C++ constructors needs to be handled
	  // as a special case in the same way as in gimple_conv.cpp when
	  // setting up the parameters.
	  throw Not_implemented("setup_riscv_function: C++ constructors");
	}

      if (lookup_attribute("RVV sizeless type", TYPE_ATTRIBUTES(type)))
	throw Not_implemented("riscv: RVV sizeless type function param");

      std::optional<Regs> arg_regs =
	regs_for_value(&rstate, param, type, RiscvRegIdx::f18 - freg_nbr);
      if (arg_regs)
	{
	  // Ensure the stack is aligned when writing values wider than
	  // one register.
	  if (reg_nbr > RiscvRegIdx::x17
	      && (*arg_regs).regs[0]
	      && (*arg_regs).regs[1])
	    {
	      uint64_t alignment;
	      if (AGGREGATE_TYPE_P(type))
		alignment = TYPE_ALIGN(type);
	      else
		alignment = TYPE_ALIGN(TYPE_MAIN_VARIANT(type));
	      if (PREFERRED_STACK_BOUNDARY < alignment)
		alignment = PREFERRED_STACK_BOUNDARY;
	      if (alignment > 2 * rstate.reg_bitsize)
		throw Not_implemented("setup_riscv_function: "
				      "too large alignment");
	      if (alignment > rstate.reg_bitsize && (stack_values.size() & 1))
		stack_values.push_back(nullptr);
	    }

	  if ((*arg_regs).regs[0])
	    {
	      if (reg_nbr > RiscvRegIdx::x17)
		stack_values.push_back((*arg_regs).regs[0]);
	      else
		{
		  Inst *reg = rstate.registers[reg_nbr++];
		  bb->build_inst(Op::WRITE, reg, (*arg_regs).regs[0]);
		}
	    }
	  if ((*arg_regs).regs[1])
	    {
	      if (reg_nbr > RiscvRegIdx::x17)
		stack_values.push_back((*arg_regs).regs[1]);
	      else
		{
		  Inst *reg = rstate.registers[reg_nbr++];
		  bb->build_inst(Op::WRITE, reg, (*arg_regs).regs[1]);
		}
	    }

	  if ((*arg_regs).fregs[0])
	    {
	      assert(freg_nbr < RiscvRegIdx::f18);
	      Inst *reg = rstate.registers[freg_nbr++];
	      bb->build_inst(Op::WRITE, reg, (*arg_regs).fregs[0]);
	    }
	  if ((*arg_regs).fregs[1])
	    {
	      assert(freg_nbr < RiscvRegIdx::f18);
	      Inst *reg = rstate.registers[freg_nbr++];
	      bb->build_inst(Op::WRITE, reg, (*arg_regs).fregs[1]);
	    }
	}
      else
	{
	  if (TREE_CODE(type) == BOOLEAN_TYPE || BITINT_TYPE_P(type))
	    {
	      uint64_t in_mem_bitsize = get_int_cst_val(TYPE_SIZE(type));
	      if (param->bitsize < in_mem_bitsize)
		{
		  Op op = TYPE_UNSIGNED(type) ? Op::ZEXT : Op::SEXT;
		  param = bb->build_inst(op, param, in_mem_bitsize);
		}
	    }
	  Inst *ptr = param_in_mem(bb, rstate, param);
	  if (reg_nbr > RiscvRegIdx::x17)
	    stack_values.push_back(ptr);
	  else
	    {
	      Inst *reg = rstate.registers[reg_nbr++];
	      bb->build_inst(Op::WRITE, reg, ptr);
	    }
	}

      param_number++;
    }

  if (!stack_values.empty())
    {
      uint32_t reg_size = rstate.reg_bitsize / 8;
      uint32_t size = stack_values.size() * reg_size;
      size = (size + 15) & ~15;   // Keep the stack 16-bytes aligned.
      Inst *size_inst = bb->value_inst(size, rstate.reg_bitsize);
      Inst *sp_reg = rstate.registers[RiscvRegIdx::x2];
      Inst *sp = bb->build_inst(Op::READ, sp_reg);
      sp = bb->build_inst(Op::SUB, sp, size_inst);
      bb->build_inst(Op::WRITE, sp_reg, sp);

      for (auto value : stack_values)
	{
	  if (!value)
	    {
	      Inst *size_inst = bb->value_inst(reg_size, sp->bitsize);
	      sp = bb->build_inst(Op::ADD, sp, size_inst);
	      continue;
	    }

	  for (uint32_t i = 0; i < reg_size; i++)
	    {
	      Inst *high = bb->value_inst(i * 8 + 7, 32);
	      Inst *low = bb->value_inst(i * 8, 32);
	      Inst *byte = bb->build_inst(Op::EXTRACT, value, high, low);
	      bb->build_inst(Op::STORE, sp, byte);
	      Inst *one = bb->value_inst(1, sp->bitsize);
	      sp = bb->build_inst(Op::ADD, sp, one);
	    }
	}
    }

  // Functionality for abort/exit.
  {
    Inst *b0 = bb->value_inst(0, 1);
    Inst *zero = bb->value_inst(0, 32);
    bb->build_inst(Op::WRITE, rstate.registers[RiscvRegIdx::abort], b0);
    bb->build_inst(Op::WRITE, rstate.registers[RiscvRegIdx::abort_san], b0);
    bb->build_inst(Op::WRITE, rstate.registers[RiscvRegIdx::exit], b0);
    bb->build_inst(Op::WRITE, rstate.registers[RiscvRegIdx::exit_val], zero);

    Inst *abort_cond =
      rstate.exit_bb->build_inst(Op::READ,
				 rstate.registers[RiscvRegIdx::abort]);
    Inst *abort_san_cond =
      rstate.exit_bb->build_inst(Op::READ,
				 rstate.registers[RiscvRegIdx::abort_san]);
    rstate.exit_bb->build_inst(Op::ABORT, abort_cond, abort_san_cond);

    Inst *exit_cond =
      rstate.exit_bb->build_inst(Op::READ,
				 rstate.registers[RiscvRegIdx::exit]);
    Inst *exit_val =
      rstate.exit_bb->build_inst(Op::READ,
				 rstate.registers[RiscvRegIdx::exit_val]);
    rstate.exit_bb->build_inst(Op::EXIT, exit_cond, exit_val);
  }

  return rstate;
}

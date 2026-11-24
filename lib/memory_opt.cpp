#include <algorithm>
#include <cassert>

#include "smtgcc.h"

namespace smtgcc {

namespace {

bool is_local_memory(Inst *inst)
{
  if (inst->op != Op::MEMORY)
    return false;
  uint64_t id = inst->args[0]->value();
  return (id >> (inst->bb->func->module->ptr_id_bits - 1)) != 0;
}

// Return a vector containing all the function's memory instructions.
std::vector<Inst *> collect_mem(Function *func)
{
  std::vector<Inst *> mem;
  for (Inst *inst = func->bbs[0]->first_inst; inst; inst = inst->next)
    {
      if (inst->op == Op::MEMORY)
	mem.push_back(inst);
    }
  return mem;
}

// Ensure the memory instructions in the IR come in the same order as in the
// mem vector.
void reorder_mem(std::vector<Inst *>& mem)
{
  if (mem.empty())
    return;

  Basic_block *bb = mem[0]->bb;
  Inst *curr_inst = bb->first_inst;
  while (curr_inst->op == Op::VALUE)
    curr_inst = curr_inst->next;
  if (curr_inst != mem[0])
    {
      mem[0]->move_before(curr_inst);
      curr_inst = mem[0];
    }
  for (auto inst : mem)
    {
      if (inst != curr_inst)
	inst->move_after(curr_inst);
      curr_inst = inst;
    }
}

// Make a copy of inst in the first BB of the function func.
Inst *clone_inst(Inst *inst, Function *func)
{
  Basic_block *bb = func->bbs[0];
  if (inst->op == Op::VALUE)
    {
      return bb->value_inst(inst->value(), inst->bitsize);
    }

  if (inst->op == Op::MEMORY)
    {
      Inst *arg1 = clone_inst(inst->args[0], func);
      Inst *arg2 = clone_inst(inst->args[1], func);
      Inst *arg3 = clone_inst(inst->args[2], func);
      return bb->build_inst(Op::MEMORY, arg1, arg2, arg3);
    }

  throw smtgcc::Not_implemented("clone_inst: unhandled instruction");
}

// Return true if the instruction is an unused memory instruction.
// Usage in the entry BB is not counted -- those are only used for
// initialization and are therefore not relevant for the function if
// the memory does not have any other use.
bool is_unused_memory(Inst *memory_inst)
{
  if (memory_inst->op != Op::MEMORY)
    return false;
  Basic_block *entry_bb = memory_inst->bb->func->bbs[0];
  assert(memory_inst->bb == entry_bb);
  if (memory_inst->used_by.empty())
    return true;

  // Check that all uses (and uses of uses) are in the entry block.
  // If not, then the memory_inst is not unused.
  std::set<Inst *> visited;
  std::vector<Inst *> sinks;
  std::vector<Inst *> worklist;
  worklist.insert(std::end(worklist), std::begin(memory_inst->used_by),
		  std::end(memory_inst->used_by));
  while (!worklist.empty())
    {
      Inst *inst = worklist.back();
      worklist.pop_back();
      if (inst->bb != entry_bb)
	return false;
      if (visited.contains(inst))
	continue;

      visited.insert(inst);
      for (auto used_by : inst->used_by)
	{
	  if (used_by->op == Op::SET_MEM_INDEF
	      || used_by->op == Op::SET_MEM_INDEF_AS1
	      || used_by->op == Op::SET_MEM_FLAG
	      || used_by->op == Op::SET_MEM_FLAG_AS1
	      || used_by->op == Op::STORE
	      || used_by->op == Op::STORE_AS1)
	    sinks.push_back(used_by);
	  worklist.push_back(used_by);
	}
    }

  // We have now verified that all uses of memory_inst are in the entry block.
  // However, this does not guarantee that the memory block is unused! For
  // example, consider code of the form
  //   int a;
  //   int *p = &a;
  // where the use of `a` in the entry block is used to initialize `p`,
  // which may be used in the body of the function. We must therefore check
  // that all the store instructions (and other "sink" instructions) identified
  // above operate on the memory_inst memory block.
  visited.clear();
  for (auto sink_inst : sinks)
    {
      assert(worklist.empty());

      worklist.push_back(sink_inst->args[0]);
      while (!worklist.empty())
	{
	  Inst *inst = worklist.back();
	  worklist.pop_back();
	  if (visited.contains(inst))
	    continue;
	  visited.insert(inst);
	  if (inst->op == Op::VALUE)
	    {
	      // A constant is always a valid starting point. Nothing to do.
	    }
	  else if (inst->op == Op::MEMORY)
	    {
	      if (inst != memory_inst)
		{
		  // memory_inst is used when initializing a different
		  // memory block. I.e. memory_inst is not unused.
		  return false;
		}
	    }
	  else
	    {
	      assert(inst->nof_args > 0);
	      for (uint64_t i = 0; i < inst->nof_args; i++)
		worklist.push_back(inst->args[i]);
	    }
	}
    }

  return true;
}

void remove_unused_memory(Inst *memory_inst)
{
  Basic_block *entry_bb = memory_inst->bb->func->bbs[0];
  assert(memory_inst->op == Op::MEMORY);
  assert(memory_inst->bb == entry_bb);

  std::vector<Inst *> worklist;
  worklist.push_back(memory_inst);
  while (!worklist.empty())
    {
      Inst *inst = worklist.back();
      assert(inst->bb == entry_bb);
      if (inst->used_by.empty())
	{
	  worklist.pop_back();
	  destroy_instruction(inst);
	}
      else
	{
	  Inst *used_by = *inst->used_by.begin();
	  worklist.push_back(used_by);
	}
    }
}

std::pair<Inst *, __int128> get_base_offset(Inst *addr)
{
  Inst *base = nullptr;
  __int128 offset = 0;
  if (addr->op == Op::VALUE)
    offset = addr->signed_value();
  else if (addr->op == Op::ADD && addr->args[1]->op == Op::VALUE)
    {
      base = addr->args[0];
      offset = addr->args[1]->signed_value();
    }
  else
    base = addr;
  return {base, offset};
}

bool may_alias(Inst *inst, std::vector<Inst *>& stores)
{
  assert(inst->op == Op::LOAD || inst->op == Op::STORE);
  auto [base, offset] = get_base_offset(inst->args[0]);
  for (auto store : stores)
    {
      auto [store_base, store_offset] = get_base_offset(store->args[0]);
      if (base != store_base)
	return true;
      if (base == store_base && offset == store_offset)
	return true;
    }
  return false;
}

void sort_stores(Basic_block *bb)
{
  struct {
    bool operator()(const Inst *a, const Inst *b) const {
      auto [a_base, a_offset] = get_base_offset(a->args[0]);
      auto [b_base, b_offset] = get_base_offset(b->args[0]);
      assert(a_base == b_base);
      return a_offset < b_offset;
    }
  } comp;

  Inst *curr_inst = bb->first_inst;
  for (;;)
    {
      while (curr_inst)
	{
	  if (curr_inst->op == Op::STORE)
	    break;
	  curr_inst = curr_inst->next;
	}

      if (!curr_inst)
	return;

      std::vector<Inst *> stores;
      stores.push_back(curr_inst);
      curr_inst = curr_inst->next;

      while (curr_inst)
	{
	  if (curr_inst->op == Op::GET_MEM_STATE
	      || curr_inst->op == Op::SET_MEM_STATE)
	    break;

	  if (curr_inst->op == Op::LOAD || curr_inst->op == Op::STORE)
	    {
	      if (may_alias(curr_inst, stores))
		break;

	      if (curr_inst->op == Op::STORE)
		stores.push_back(curr_inst);
	    }
	  curr_inst = curr_inst->next;
	}

      if (stores.size() > 1
	  && !std::is_sorted(stores.begin(), stores.end(), comp))
	{
	  Inst *next = stores.back()->next;
	  std::sort(stores.begin(), stores.end(), comp);
	  for (auto store : stores)
	    store->move_before(next);
	}
    }
}

Inst *get_value(Inst *inst)
{
  if (inst->op != Op::LOAD)
    return nullptr;

  Inst *ptr = inst->args[0];
  Inst *memory = nullptr;
  if (ptr->op == Op::MEMORY)
    memory = ptr;
  else if (ptr->op == Op::ADD
	   && ptr->args[0]->op == Op::MEMORY
	   && ptr->args[1]->op == Op::VALUE)
    memory = ptr->args[0];
  if (!memory)
    return nullptr;

  if (!(memory->args[2]->value() & MEM_CONST))
    return nullptr;

  Basic_block *entry_bb = inst->bb->func->bbs[0];
  for (Inst *inst = entry_bb->last_inst; inst; inst = inst->prev)
    {
      if (inst->op == Op::STORE
	  && (inst->args[0] == ptr
	      || (inst->args[0]->op == Op::ADD
		  && ptr->op == Op::ADD
		  && inst->args[0]->args[0] == ptr->args[0]
		  && inst->args[0]->args[1] == ptr->args[1])))
	return inst->args[1];
    }

  return nullptr;
}

void forward_const(Function *func)
{
  for (auto bb : func->bbs)
    {
      if (bb == func->bbs[0])
	{
	  // The entry block may, in some cases (such as for bit fields),
	  // create the value by a sequence where it loads/stores the
	  // value multiple times, and this naive forwarding implementation
	  // then creates values that are used before being defined. But
	  // there is no need to forward within the entry block, so just
	  // skip it.
	  continue;
	}

      for (Inst *inst = bb->first_inst; inst;)
	{
	  Inst *next_inst = inst->next;
	  if (Inst *value = get_value(inst))
	    {
	      inst->replace_all_uses_with(value);
	      destroy_instruction(inst);
	    }
	  inst = next_inst;
	}
    }
}

void expand_memmove_memset(Function *func)
{
  for (auto bb : func->bbs)
    {
      for (Inst *inst = bb->first_inst; inst;)
	{
	  Inst *next_inst = inst->next;

	  if (inst->op == Op::LOAD_LE
	      || inst->op == Op::GET_MEM_INDEF_LE)
	    {
	      Op load_op;
	      if (inst->op == Op::LOAD_LE)
		load_op = Op::LOAD;
	      else
		load_op = Op::GET_MEM_INDEF;
	      Inst *orig_ptr = inst->args[0];
	      uint64_t size = inst->args[1]->value();
	      Inst *value = create_inst(load_op, orig_ptr);
	      value->insert_before(inst);
	      for (uint64_t i = 1; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  Inst *data_byte = create_inst(load_op, ptr);
		  data_byte->insert_before(inst);
		  value = create_inst(Op::CONCAT, data_byte, value);
		  value->insert_before(inst);
		}
	      inst->replace_all_uses_with(value);
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::LOAD_BE
		   || inst->op == Op::GET_MEM_INDEF_BE)
	    {
	      Op load_op;
	      if (inst->op == Op::LOAD_BE)
		load_op = Op::LOAD;
	      else
		load_op = Op::GET_MEM_INDEF;
	      Inst *orig_ptr = inst->args[0];
	      uint64_t size = inst->args[1]->value();
	      Inst *offset = bb->value_inst(size - 1, orig_ptr->bitsize);
	      Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
	      ptr->insert_before(inst);
	      Inst *value = create_inst(load_op, ptr);
	      value->insert_before(inst);
	      for (uint64_t i = 1; i < size; i++)
		{
		  offset = bb->value_inst(size - 1 - i, orig_ptr->bitsize);
		  ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  Inst *data_byte = create_inst(load_op, ptr);
		  data_byte->insert_before(inst);
		  value = create_inst(Op::CONCAT, data_byte, value);
		  value->insert_before(inst);
		}
	      inst->replace_all_uses_with(value);
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::GET_MEM_FLAG_LE)
	    {
	      Inst *orig_ptr = inst->args[0];
	      uint64_t size = inst->args[1]->value();
	      Inst *value = create_inst(Op::GET_MEM_FLAG, orig_ptr);
	      value->insert_before(inst);
	      value = create_inst(Op::SEXT, value, value->bitsize + 7);
	      value->insert_before(inst);
	      for (uint64_t i = 1; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  Inst *data_byte = create_inst(Op::GET_MEM_FLAG, ptr);
		  data_byte->insert_before(inst);
		  value = create_inst(Op::CONCAT, data_byte, value);
		  value->insert_before(inst);
		  value = create_inst(Op::SEXT, value, value->bitsize + 7);
		  value->insert_before(inst);
		}
	      inst->replace_all_uses_with(value);
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::GET_MEM_FLAG_BE)
	    {
	      Inst *orig_ptr = inst->args[0];
	      uint64_t size = inst->args[1]->value();
	      Inst *offset = bb->value_inst(size - 1, orig_ptr->bitsize);
	      Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
	      ptr->insert_before(inst);
	      Inst *value = create_inst(Op::GET_MEM_FLAG, orig_ptr);
	      value->insert_before(inst);
	      value = create_inst(Op::SEXT, value, value->bitsize + 7);
	      value->insert_before(inst);
	      for (uint64_t i = 1; i < size; i++)
		{
		  offset = bb->value_inst(size - 1 - i, orig_ptr->bitsize);
		  ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  Inst *data_byte = create_inst(Op::GET_MEM_FLAG, ptr);
		  data_byte->insert_before(inst);
		  value = create_inst(Op::CONCAT, data_byte, value);
		  value->insert_before(inst);
		  value = create_inst(Op::SEXT, value, value->bitsize + 7);
		  value->insert_before(inst);
		}
	      inst->replace_all_uses_with(value);
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::STORE_LE
		   || inst->op == Op::SET_MEM_INDEF_LE)
	    {
	      Op store_op;
	      if (inst->op == Op::STORE_LE)
		store_op = Op::STORE;
	      else
		store_op = Op::SET_MEM_INDEF;
	      Inst *orig_ptr = inst->args[0];
	      Inst *value = inst->args[1];
	      uint64_t size = value->bitsize / 8;
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  uint32_t hi = i * 8 + 7;
		  uint32_t lo = i * 8;
		  Inst *data_byte = create_inst(Op::EXTRACT, value, hi, lo);
		  data_byte->insert_before(inst);
		  data_byte = simplify_inst(data_byte);
		  Inst *store = create_inst(store_op, ptr, data_byte);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::STORE_BE
		   || inst->op == Op::SET_MEM_INDEF_BE)
	    {
	      Op store_op;
	      if (inst->op == Op::STORE_BE)
		store_op = Op::STORE;
	      else
		store_op = Op::SET_MEM_INDEF;
	      Inst *orig_ptr = inst->args[0];
	      Inst *value = inst->args[1];
	      uint64_t size = value->bitsize / 8;
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  uint32_t hi = (size - i - 1) * 8 + 7;
		  uint32_t lo = (size - i - 1) * 8;
		  Inst *data_byte = create_inst(Op::EXTRACT, value, hi, lo);
		  data_byte->insert_before(inst);
		  data_byte = simplify_inst(data_byte);
		  Inst *store = create_inst(store_op, ptr, data_byte);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::SET_MEM_FLAG_LE)
	    {
	      Inst *orig_ptr = inst->args[0];
	      Inst *value = inst->args[1];
	      Inst *zero = bb->value_inst(0, 8);
	      uint64_t size = value->bitsize / 8;
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  uint32_t hi = i * 8 + 7;
		  uint32_t lo = i * 8;
		  Inst *data_byte = create_inst(Op::EXTRACT, value, hi, lo);
		  data_byte->insert_before(inst);
		  data_byte = simplify_inst(data_byte);
		  Inst *flag = create_inst(Op::NE, data_byte, zero);
		  flag->insert_before(inst);
		  Inst *store = create_inst(Op::SET_MEM_FLAG, ptr, flag);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::SET_MEM_FLAG_BE)
	    {
	      Inst *orig_ptr = inst->args[0];
	      Inst *value = inst->args[1];
	      Inst *zero = bb->value_inst(0, 8);
	      uint64_t size = value->bitsize / 8;
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  uint32_t hi = (size - i - 1) * 8 + 7;
		  uint32_t lo = (size - i - 1) * 8;
		  Inst *data_byte = create_inst(Op::EXTRACT, value, hi, lo);
		  data_byte->insert_before(inst);
		  data_byte = simplify_inst(data_byte);
		  Inst *flag = create_inst(Op::NE, data_byte, zero);
		  flag->insert_before(inst);
		  Inst *store = create_inst(Op::SET_MEM_FLAG, ptr, flag);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::MEMSET
		   || inst->op == Op::MEMSET_MEM_FLAG
		   || inst->op == Op::MEMSET_MEM_INDEF)
	    {
	      Op store_op;
	      std::string name;
	      if (inst->op == Op::MEMSET)
		{
		  store_op = Op::STORE;
		  name = "Op::MEMSET";
		}
	      else if (inst->op == Op::MEMSET_MEM_FLAG)
		{
		  store_op = Op::SET_MEM_FLAG;
		  name = "Op::MEMSET_MEM_FLAG";
		}
	      else
		{
		  store_op = Op::SET_MEM_INDEF;
		  name = "Op::MEMSET_MEM_INDEF";
		}
	      Inst *orig_ptr = inst->args[0];
	      Inst *value = inst->args[1];
	      if (inst->args[2]->op != Op::VALUE)
		throw smtgcc::Not_implemented("non-constant " + name + " size");
	      uint64_t size = inst->args[2]->value();
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_ptr->bitsize);
		  Inst *ptr = create_inst(Op::ADD, orig_ptr, offset);
		  ptr->insert_before(inst);
		  ptr = simplify_inst(ptr);
		  Inst *store = create_inst(store_op, ptr, value);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }
	  else if (inst->op == Op::MEMMOVE
		   || inst->op == Op::MEMMOVE_MEM_FLAG
		   || inst->op == Op::MEMMOVE_MEM_INDEF)
	    {
	      Op load_op;
	      Op store_op;
	      std::string name;
	      if (inst->op == Op::MEMMOVE)
		{
		  load_op = Op::LOAD;
		  store_op = Op::STORE;
		  name = "Op::MEMMOVE";
		}
	      else if (inst->op == Op::MEMMOVE_MEM_FLAG)
		{
		  load_op = Op::GET_MEM_FLAG;
		  store_op = Op::SET_MEM_FLAG;
		  name = "Op::MEMMOVE_MEM_FLAG";
		}
	      else
		{
		  load_op = Op::GET_MEM_INDEF;
		  store_op = Op::SET_MEM_INDEF;
		  name = "Op::MEMMOVE_MEM_INDEF";
		}
	      Inst *orig_dst_ptr = inst->args[0];
	      Inst *orig_src_ptr = inst->args[1];
	      if (inst->args[2]->op != Op::VALUE)
		throw smtgcc::Not_implemented("non-constant " + name + " size");
	      uint64_t size = inst->args[2]->value();
	      std::vector<std::pair<Inst*, Inst*>> insts;
	      insts.reserve(size);
	      for (uint64_t i = 0; i < size; i++)
		{
		  Inst *offset = bb->value_inst(i, orig_dst_ptr->bitsize);

		  Inst *dst_ptr = create_inst(Op::ADD, orig_dst_ptr, offset);
		  dst_ptr->insert_before(inst);
		  dst_ptr = simplify_inst(dst_ptr);

		  Inst *src_ptr = create_inst(Op::ADD, orig_src_ptr, offset);
		  src_ptr->insert_before(inst);
		  src_ptr = simplify_inst(src_ptr);
		  Inst *value = create_inst(load_op, src_ptr);
		  value->insert_before(inst);

		  insts.push_back({dst_ptr, value});
		}
	      for (auto [ptr, value] : insts)
		{
		  Inst *store = create_inst(store_op, ptr, value);
		  store->insert_before(inst);
		}
	      destroy_instruction(inst);
	    }

	  inst = next_inst;
	}
    }
}

bool is_valid_address_space_use(Inst *inst, std::vector<Inst*>& mem_uses)
{
  for (auto use : inst->used_by)
    {
      switch (use->op)
	{
	case Op::ADD:
	  if (use->args[1]->op != Op::VALUE)
	    return false;
	  if (!is_valid_address_space_use(use, mem_uses))
	    return false;
	  break;
	case Op::LOAD:
	case Op::GET_MEM_FLAG:
	case Op::GET_MEM_INDEF:
	  mem_uses.push_back(use);
	  break;
	case Op::STORE:
	case Op::SET_MEM_FLAG:
	case Op::SET_MEM_INDEF:
	  if (use->args[1] == inst)
	    return false;
	  mem_uses.push_back(use);
	  break;
	case Op::EXTRACT_MEM_ID:
	case Op::IS_UB_MEM_ACCESS0:
	case Op::IS_UB_MEM_ACCESS1:
	case Op::IS_UB_MEM_ACCESS2:
	case Op::IS_UB_MEM_OVERLAP:
	  break;
	default:
	  return false;
	}
    }

    return true;
}

void local_mem_address_space(Inst *mem)
{
  assert(mem->op == Op::MEMORY);
  if (!is_local_memory(mem))
    return;
  if (mem->args[2]->value() & MEM_KEEP)
    return;

  std::vector<Inst*> mem_uses;
  if (!is_valid_address_space_use(mem, mem_uses))
    return;
  if (mem_uses.empty())
    return;

  for (auto mem_use : mem_uses)
    {
      Inst *inst = nullptr;
      switch (mem_use->op)
	{
	case Op::LOAD:
	  inst = create_inst(Op::LOAD_AS1, mem_use->args[0]);
	  break;
	case Op::GET_MEM_FLAG:
	  inst = create_inst(Op::GET_MEM_FLAG_AS1, mem_use->args[0]);
	  break;
	case Op::GET_MEM_INDEF:
	  inst = create_inst(Op::GET_MEM_INDEF_AS1, mem_use->args[0]);
	  break;
	case Op::STORE:
	  inst = create_inst(Op::STORE_AS1, mem_use->args[0], mem_use->args[1]);
	  break;
	case Op::SET_MEM_FLAG:
	  inst = create_inst(Op::SET_MEM_FLAG_AS1, mem_use->args[0],
			     mem_use->args[1]);
	  break;
	case Op::SET_MEM_INDEF:
	  inst = create_inst(Op::SET_MEM_INDEF_AS1, mem_use->args[0],
			     mem_use->args[1]);
	  break;
	default:
	  throw smtgcc::Not_implemented("local_mem_address_space: "
					"unknown instruction");
	}
      inst->insert_before(mem_use);
      if (inst->has_lhs())
	mem_use->replace_all_uses_with(inst);
      destroy_instruction(mem_use);
    }
}

} // end anonymous namespace

void canonicalize_memory(Function *func)
{
  // Expand Op::MEMMOVE and Op::MEMSET into loads and stores.
  expand_memmove_memset(func);

  // Substitute load from constant memory with the actual value. This is
  // also done by later load-to-store forwarding, but doing it here may
  // remove the need to set up the constant memory and therefore make
  // more code CSE and leave less memory for the SMT solver to track.
  forward_const(func);

  // The Op::LOAD_BE/Op::LOAD_LE expansion may create a large number of
  // useless instructions when only a few bytes are extracted from the
  // object. This is common for large vectors when forwprop changes
  //   _2 = *x_4(D);
  //   _7 = BIT_FIELD_REF <_2, 64, 0>;
  //   _9 = BIT_FIELD_REF <_2, 64, 64>;
  //  ...
  // to
  //   _7 = BIT_FIELD_REF <*x_4(D), 64, 0>;
  //   _9 = BIT_FIELD_REF <*x_4(D), 64, 64>;
  //   ...
  //
  // These are not eliminated by DCE as it does not know that only a few
  // bits are used. Run simplify_insts to get rid of the Op::EXTRACT.
  // TODO: This should be fixed by not generating the dead instructions
  // to begin with. Either when expanding the GIMPLE or when expanding
  // the loads. On the other hand, the problem will mostly go away when
  // we move the expansion to the converter, as the redundant loads will
  // then be CSEd directly when created.
  simplify_insts(func);

  // Dead instructions using Op::MEMORY may make the code below treat the
  // memory as used. Run DCE first to ensure we get the intended result.
  dead_code_elimination(func);

  std::vector<Inst *> func_mem = collect_mem(func);

  for (auto mem : func_mem)
    local_mem_address_space(mem);

  // Remove unused global memory.
  std::vector<Inst *> remove;
  for (size_t i = 0; i < func_mem.size(); i++)
    {
      if (is_local_memory(func_mem[i]))
	break;
      __int128 arg3 = func_mem[i]->args[2]->value();
      if (!(arg3 & MEM_KEEP) && is_unused_memory(func_mem[i]))
	remove.push_back(func_mem[i]);
    }

  // Remove unused local memory.
  for (auto inst : func_mem)
    {
      if (!(inst->args[2]->value() & MEM_KEEP)
	  && is_local_memory(inst)
	  && is_unused_memory(inst))
	remove.push_back(inst);
    }

  if (!remove.empty())
    {
      for (auto inst : remove)
	remove_unused_memory(inst);

      // Removing memory may open up new opportunities. For example, consider:
      //   int b;
      //   int *p = &b;
      // b may become dead after we remove p. Therefore, we need to rerun the
      // pass.
      canonicalize_memory(func);
    }
}

// This function makes the memory instructions consistent between src and tgt:
//  * src and tgt have the same global memory instructions
//  * global memory that is unused in both src and tgt is removed
//  * unused local memory is removed
//  * the memory instructions are emitted in the same order
// This makes checking faster as more can be CSEd between src and tgt.
void canonicalize_memory(Module *module)
{
  Function *src = module->functions[0];
  Function *tgt = module->functions[1];
  if (src->name != "src")
    std::swap(src, tgt);

  struct {
    bool operator()(const Inst *a, const Inst *b) const {
      return a->args[0]->value() < b->args[0]->value();
    }
  } comp;

  // Expand Op::MEMMOVE and Op::MEMSET into loads and stores.
  expand_memmove_memset(src);
  expand_memmove_memset(tgt);

  // Substitute load from constant memory with the actual value. This is
  // also done by later load-to-store forwarding, but doing it here may
  // remove the need to set up the constant memory and therefore make
  // more code CSE and leave less memory for the SMT solver to track.
  forward_const(src);
  forward_const(tgt);

  // The Op::LOAD_BE/Op::LOAD_LE expansion may create a large number of
  // useless instructions when only a few bytes are extracted from the
  // object. This is common for large vectors when forwprop changes
  //   _2 = *x_4(D);
  //   _7 = BIT_FIELD_REF <_2, 64, 0>;
  //   _9 = BIT_FIELD_REF <_2, 64, 64>;
  //  ...
  // to
  //   _7 = BIT_FIELD_REF <*x_4(D), 64, 0>;
  //   _9 = BIT_FIELD_REF <*x_4(D), 64, 64>;
  //   ...
  //
  // These are not eliminated by DCE as it does not know that only a few
  // bits are used. Run simplify_insts to get rid of the Op::EXTRACT.
  // TODO: This should be fixed by not generating the dead instructions
  // to begin with. Either when expanding the GIMPLE or when expanding
  // the loads. On the other hand, the problem will mostly go away when
  // we move the expansion to the converter, as the redundant loads will
  // then be CSEd directly when created.
  simplify_insts(module);

  // Dead instructions using Op::MEMORY may make the code below treat the
  // memory as used. Run DCE first to ensure we get the intended result.
  dead_code_elimination(module);

  std::vector<Inst *> src_mem = collect_mem(src);
  std::vector<Inst *> tgt_mem = collect_mem(tgt);

  for (auto mem : src_mem)
    local_mem_address_space(mem);
  for (auto mem : tgt_mem)
    local_mem_address_space(mem);

  std::sort(src_mem.begin(), src_mem.end(), comp);
  std::sort(tgt_mem.begin(), tgt_mem.end(), comp);

  // Add missing global memory instructions.
  std::vector<Inst *> missing_src;
  std::vector<Inst *> missing_tgt;
  std::set_difference(tgt_mem.begin(), tgt_mem.end(),
		      src_mem.begin(), src_mem.end(),
		      std::back_inserter(missing_src), comp);
  std::set_difference(src_mem.begin(), src_mem.end(),
		      tgt_mem.begin(), tgt_mem.end(),
		      std::back_inserter(missing_tgt), comp);
  for (auto inst : missing_src)
    {
      if (!is_local_memory(inst))
	src_mem.push_back(clone_inst(inst, src));
    }
  for (auto inst : missing_tgt)
    {
      if (!is_local_memory(inst))
	tgt_mem.push_back(clone_inst(inst, tgt));
    }

  // Ensure that both src and tgt use the same instruction order.
  // The global memory is placed before the local memory.
  std::sort(src_mem.begin(), src_mem.end(), comp);
  std::sort(tgt_mem.begin(), tgt_mem.end(), comp);
  reorder_mem(src_mem);
  reorder_mem(tgt_mem);

  // Remove global memory that is unused in both src and tgt.
  std::vector<Inst *> remove;
  for (size_t i = 0; i < src_mem.size(); i++)
    {
      if (is_local_memory(src_mem[i]))
	break;
      __int128 src_arg1 = src_mem[i]->args[0]->value();
      __int128 src_arg2 = src_mem[i]->args[1]->value();
      __int128 src_arg3 = src_mem[i]->args[2]->value();
      __int128 tgt_arg1 = tgt_mem[i]->args[0]->value();
      __int128 tgt_arg2 = tgt_mem[i]->args[1]->value();
      __int128 tgt_arg3 = tgt_mem[i]->args[2]->value();
      if (!(src_arg3 & MEM_KEEP)
	  && src_arg1 == tgt_arg1
	  && src_arg2 == tgt_arg2
	  && src_arg3 == tgt_arg3
	  && is_unused_memory(src_mem[i])
	  && is_unused_memory(tgt_mem[i]))
	{
	  remove.push_back(src_mem[i]);
	  remove.push_back(tgt_mem[i]);
	}
    }

  // Remove unused local memory.
  for (auto inst : src_mem)
    {
      if (!(inst->args[2]->value() & MEM_KEEP)
	  && is_local_memory(inst)
	  && is_unused_memory(inst))
	remove.push_back(inst);
    }
  for (auto inst : tgt_mem)
    {
      if (!(inst->args[2]->value() & MEM_KEEP)
	  && is_local_memory(inst)
	  && is_unused_memory(inst))
	remove.push_back(inst);
    }

  if (!remove.empty())
    {
      for (auto inst : remove)
	{
	  remove_unused_memory(inst);
	}

      // Removing memory may open up new opportunities. For example, consider:
      //   int b;
      //   int *p = &b;
      // b may become dead after we remove p. Therefore, we need to rerun the
      // pass.
      canonicalize_memory(module);
    }
}

void sort_stores(Function *func)
{
  for (auto bb : func->bbs)
    sort_stores(bb);
}

void sort_stores(Module *module)
{
  for (auto func : module->functions)
    sort_stores(func);
}

} // end namespace smtgcc

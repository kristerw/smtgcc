#include <fstream>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "smtgcc.h"

using namespace std::string_literals;

using namespace smtgcc;

namespace smtgcc {
namespace {

struct Parser : public ParserBase {
  Parser(m68k_state *rstate)
    : ParserBase(rstate->sym_name2mem)
    , rstate{rstate} {}

  enum class Cond_code {
    CC, CS, EQ, GE, GT, HI, LE, LS, LT, MI, NE, PL, VC, VS, F, T
  };

  enum class Lexeme {
    label,
    label_def,
    name,
    areg,
    dreg,
    freg,
    integer,
    hex,
    comma,
    at,
    colon,
    hash,
    plus,
    minus,
    asterisk,
    left_paren,
    right_paren,
    left_brace,
    right_brace,
    string
  };

  struct Token {
    Lexeme kind;
    int pos;
    int size;
  };
  std::vector<Token> tokens;
  std::map<std::string, size_t, std::less<>> label_name2offset;
  Inst *function_data_mem = nullptr;

  Function *parse(std::string const& file_name);

  m68k_state *rstate;
  Module *module;
  Function *src_func;

private:
  Function *func = nullptr;
  Basic_block *bb = nullptr;
  std::map<std::string_view, Basic_block *> label2bb;
  std::map<uint32_t, Inst *> id2inst;

  void skip_space_and_comments();
  void lex_label_or_label_def();
  void lex_hex();
  void lex_integer();
  void lex_string();
  void lex_name();
  void lex_reg();

  uint32_t get_u32(const char *p);
  unsigned __int128 get_hex(const char *p);
  Inst *get_integer(unsigned idx, uint32_t bitsize = 32);
  Inst *get_hex(unsigned idx, uint32_t bitsize = 32);
  Inst *get_hex_or_integer(unsigned idx, uint32_t bitsize = 32);
  bool is_kind(unsigned idx, Lexeme kind);
  bool is_postincrement(unsigned idx);
  bool is_predecrement(unsigned idx);
  Inst *get_areg(unsigned idx);
  Inst *get_areg_value(unsigned idx, uint32_t bitsize = 32);
  Inst *get_dreg(unsigned idx);
  Inst *get_dreg_value(unsigned idx, uint32_t bitsize = 32);
  Inst *get_reg(unsigned idx);
  Inst *get_reg_value(unsigned idx);
  std::pair<Inst *, Inst *> get_freg(unsigned idx);
  Inst *get_freg_value(unsigned idx, uint32_t bitsize);
  std::pair<Inst *, unsigned> get_bitfield_value(unsigned idx, Inst **offwidth = nullptr);
  void write_areg(Inst *reg, Inst *value);
  void write_dreg(Inst *reg, Inst *value);
  void write_freg(std::pair<Inst *, Inst *> reg, Inst *value);
  void set_xnzvc(Inst *x, Inst *n, Inst *z, Inst *v, Inst *c);
  void set_nz00(Inst *inst);

  std::string_view token_string(const Token& tok);
  std::string_view get_name(unsigned idx);
  void build_mem(const std::string& sym_name);
  std::pair<Inst *, unsigned> get_addr_basic_indirect(unsigned idx,
						      uint32_t access_bitsize);
  std::pair<Inst *, unsigned> get_addr_other(unsigned idx);
  std::pair<Inst *, unsigned> get_addr(unsigned idx, uint32_t access_bitsize);
  std::pair<Inst *, unsigned> get_imm(unsigned idx, uint32_t bitsize = 32);
  Basic_block *get_bb(unsigned idx);
  Basic_block *get_bb_def(unsigned idx);
  void get_comma(unsigned idx);
  void get_plus(unsigned idx);
  void get_colon(unsigned idx);
  void get_hash(unsigned idx);
  void get_left_brace(unsigned idx);
  void get_right_brace(unsigned idx);
  void get_left_paren(unsigned idx);
  void get_right_paren(unsigned idx);
  void get_end_of_line(unsigned idx);
  Inst *gen_ffs(Inst *arg);
  Inst *build_cond(Cond_code cc);
  void process_binary_bitwise(Op op, uint32_t bitsize);
  void process_add(uint32_t bitsize, bool is_addx = false);
  void process_sub(uint32_t bitsize, bool is_subx = false);
  void process_mul(uint32_t bitsize, bool is_signed = false);
  void process_fbinary(Op op, uint32_t bitsize);
  void process_shift(Op op, uint32_t bitsize);
  void process_rol(uint32_t bitsize);
  void process_ror(uint32_t bitsize);
  void process_clr(uint32_t bitsize);
  void process_cmp(uint32_t bitsize);
  void process_exg();
  void process_ext(uint32_t src_bitsize, uint32_t dest_bitsize);
  void process_fmove(uint32_t bitsize);
  void process_jcc(Cond_code cc);
  void process_jra();
  void process_dbra();
  void process_rts();
  void process_trap();
  void process_nop();
  void process_swap();
  void process_bfext(Op op);
  void process_bfffo();
  void process_bftst();
  void process_bchg();
  void process_bclr();
  void process_bset();
  void process_btst();
  void process_lea();
  void process_pea();
  void process_link();
  void process_unlk();
  void process_move(uint32_t bitsize);
  void process_movem_load(uint32_t bitsize);
  void process_movem_store(uint32_t bitsize);
  void process_movem(uint32_t bitsize);
  void process_moveq();
  void process_neg(uint32_t bitsize, bool is_negx = false);
  void process_not(uint32_t bitsize);
  void process_scc(Cond_code cc);
  void process_tst(uint32_t bitsize);
  void process_call();

  void parse_function();
  void lex_line();
  void parse_function_data();
};

void Parser::skip_space_and_comments()
{
  while (isspace(buf[pos]) && buf[pos] != '\n')
    pos++;
}

void Parser::lex_label_or_label_def()
{
  assert(buf[pos] == '.');
  int start_pos = pos;
  pos++;
  if (buf[pos] != 'L')
    throw Parse_error("expected 'L' after '.'", line_number);

  pos++;
  if (!isdigit(buf[pos]))
    throw Parse_error("expected a digit after \".L\"", line_number);
  pos++;
  while (isdigit(buf[pos]))
    pos++;
  if (buf[pos] == ':')
    {
      pos++;
      tokens.emplace_back(Lexeme::label_def, start_pos, pos - start_pos);
    }
  else
    tokens.emplace_back(Lexeme::label, start_pos, pos - start_pos);
}

void Parser::lex_hex()
{
  assert(buf[pos] == '0');
  int start_pos = pos;
  pos++;
  assert(buf[pos] == 'x' || buf[pos] == 'X');
  pos++;
  if (!isxdigit(buf[pos]))
    throw Parse_error("expected a hex digit after 0x", line_number);
  while (isxdigit(buf[pos]))
    pos++;
  tokens.emplace_back(Lexeme::hex, start_pos, pos - start_pos);
}

void Parser::lex_integer()
{
  int start_pos = pos;
  if (buf[pos] == '-')
    pos++;
  assert(isdigit(buf[pos]));
  pos++;
  if (isdigit(buf[pos]) && buf[pos - 1] == '0')
    throw Parse_error("octal numbers are not supported", line_number);
  while (isdigit(buf[pos]))
    pos++;
  tokens.emplace_back(Lexeme::integer, start_pos, pos - start_pos);
}

void Parser::lex_string()
{
  assert(buf[pos] == '"');
  int start_pos = pos;
  pos++;
  while (buf[pos] != '"')
    pos++;
  pos++;
  tokens.emplace_back(Lexeme::string, start_pos, pos - start_pos);
}

void Parser::lex_name()
{
  assert(isalpha(buf[pos])
	 || buf[pos] == '_'
	 || buf[pos] == '.'
	 || buf[pos] == '$');
  int start_pos = pos;
  pos++;
  while (isalnum(buf[pos])
	 || buf[pos] == '/'
	 || buf[pos] == '_'
	 || buf[pos] == '.'
	 || buf[pos] == '$')
    pos++;
  tokens.emplace_back(Lexeme::name, start_pos, pos - start_pos);
}

void Parser::lex_reg()
{
  assert(buf[pos] == '%');
  int start_pos = pos++;
  if (buf[pos] == 'd' && ('0' <= buf[pos + 1] && buf[pos + 1] <= '7'))
    {
      pos += 2;
      tokens.emplace_back(Lexeme::dreg, start_pos, pos - start_pos);
    }
  else if (buf[pos] == 'a' && ('0' <= buf[pos + 1] && buf[pos + 1] <= '7'))
    {
      pos += 2;
      tokens.emplace_back(Lexeme::areg, start_pos, pos - start_pos);
    }
  else if (buf[pos] == 'f' && buf[pos + 1] == 'p')
    {
      if ('0' <= buf[pos + 2] && buf[pos + 2] <= '7')
	{
	  pos += 3;
	  tokens.emplace_back(Lexeme::freg, start_pos, pos - start_pos);
	}
      else
	{
	  pos += 2;
	  tokens.emplace_back(Lexeme::areg, start_pos, pos - start_pos);
	}
    }
  else if (buf[pos] == 's' && buf[pos + 1] == 'p')
    {
      pos += 2;
      tokens.emplace_back(Lexeme::areg, start_pos, pos - start_pos);
    }
  else if (buf[pos] == 'p' && buf[pos + 1] == 'c')
    throw Parse_error("register %pc not implemented", line_number);
  else if (buf[pos] == 'c' && buf[pos + 1] == 'c' && buf[pos + 2] == 'r')
    throw Parse_error("register %ccr not implemented", line_number);
  else
    throw Parse_error("invalid register", line_number);
}

uint32_t Parser::get_u32(const char *p)
{
  assert(isdigit(*p));
  unsigned __int128 value = 0;
  while (isdigit(*p))
    {
      value = value * 10 + (*p++ - '0');
      if (value > std::numeric_limits<uint32_t>::max())
	throw Parse_error("too large decimal integer value", line_number);
    }
  return value;
}

unsigned __int128 Parser::get_hex(const char *p)
{
  const unsigned __int128 max_val = -1;
  unsigned __int128 value = 0;
  p += 2;
  while (isxdigit(*p))
    {
      if (value > (max_val >> 4))
	throw Parse_error("too large hexadecimal value", line_number);
      unsigned nibble;
      if (isdigit(*p))
	nibble = *p - '0';
      else if (isupper(*p))
	nibble = 10 + (*p - 'A');
      else
	nibble = 10 + (*p - 'a');
      value = (value << 4) | nibble;
      p++;
    }
  return value;
}

Inst *Parser::get_integer(unsigned idx, uint32_t bitsize)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::integer)
    throw Parse_error("expected a decimal integer instead of "
		      + std::string(token_string(tokens[idx])), line_number);

  int pos = tokens[idx].pos;
  if (buf[pos] == '-')
    pos++;
  unsigned __int128 val = get_u32(&buf[pos]);
  if (buf[tokens[idx].pos] == '-')
    val = -val;
  return bb->value_inst(val, bitsize);
}

Inst *Parser::get_hex(unsigned idx, uint32_t bitsize)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::hex)
    throw Parse_error("expected a hexadecimal integer instead of "
		      + std::string(token_string(tokens[idx])), line_number);

  int pos = tokens[idx].pos;
  unsigned __int128 val = get_hex(&buf[pos]);
  return bb->value_inst(val, bitsize);
}

Inst *Parser::get_hex_or_integer(unsigned idx, uint32_t bitsize)
{
  if (is_kind(idx, Lexeme::integer))
    return get_integer(idx, bitsize);
  else
    return get_hex(idx, bitsize);
}

bool Parser::is_kind(unsigned idx, Lexeme kind)
{
  if (tokens.size() <= idx)
    return false;
  return tokens[idx].kind == kind;
}

bool Parser::is_postincrement(unsigned idx)
{
  return (is_kind(idx, Lexeme::left_paren)
	  && is_kind(idx + 1, Lexeme::areg)
	  && is_kind(idx + 2, Lexeme::right_paren)
	  && is_kind(idx + 3, Lexeme::plus));
}

bool Parser::is_predecrement(unsigned idx)
{
  return (is_kind(idx, Lexeme::minus)
	  && is_kind(idx + 1, Lexeme::left_paren)
	  && is_kind(idx + 2, Lexeme::areg)
	  && is_kind(idx + 3, Lexeme::right_paren));
}

Inst *Parser::get_areg(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::areg)
    throw Parse_error("expected an a-register instead of "
		      + std::string(token_string(tokens[idx])), line_number);
  uint32_t value;
  if (buf[tokens[idx].pos + 1] == 's')
    value = 7;
  else if (buf[tokens[idx].pos + 1] == 'f')
    value = 6;
  else
    value = buf[tokens[idx].pos + 2] - '0';
  return rstate->registers[M68kRegIdx::a0 + value];
}

Inst *Parser::get_areg_value(unsigned idx, uint32_t bitsize)
{
  return bb->build_trunc(bb->build_inst(Op::READ, get_areg(idx)), bitsize);
}

Inst *Parser::get_dreg(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::dreg)
    throw Parse_error("expected a d-register instead of "
		      + std::string(token_string(tokens[idx])), line_number);
  uint32_t value = buf[tokens[idx].pos + 2] - '0';
  return rstate->registers[M68kRegIdx::d0 + value];
}

Inst *Parser::get_dreg_value(unsigned idx, uint32_t bitsize)
{
  return bb->build_trunc(bb->build_inst(Op::READ, get_dreg(idx)), bitsize);
}

Inst *Parser::get_reg(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind == Lexeme::dreg)
    return get_dreg(idx);
  else
    return get_areg(idx);
}

Inst *Parser::get_reg_value(unsigned idx)
{
  return bb->build_inst(Op::READ, get_reg(idx));
}

std::pair<Inst *, Inst *> Parser::get_freg(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::freg)
    throw Parse_error("expected a fp-register instead of "
		      + std::string(token_string(tokens[idx])), line_number);
  uint32_t value = buf[tokens[idx].pos + 3] - '0';
  Inst *reg64 = rstate->registers[M68kRegIdx::fp0_64 + value];
  Inst * reg32 = rstate->registers[M68kRegIdx::fp0_32 + value];
  return {reg64, reg32};
}

Inst *Parser::get_freg_value(unsigned idx, uint32_t bitsize)
{
  assert(bitsize == 64 || bitsize == 32);
  auto [reg64, reg32] = get_freg(idx);
  return bb->build_inst(Op::READ, bitsize == 64 ? reg64 : reg32);
}

std::pair<Inst *, unsigned> Parser::get_bitfield_value(unsigned idx, Inst **offwidth)
{
  Inst *inst;
  if (is_kind(idx, Lexeme::dreg))
    inst = get_dreg_value(idx++);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, 32);
      inst = bb->build_inst(Op::LOAD_BE, ptr, 4);
    }
  get_left_brace(idx++);
  get_hash(idx++);
  Inst *offset = get_integer(idx++, 32);
  get_colon(idx++);
  get_hash(idx++);
  Inst *width = get_integer(idx++, 32);
  get_right_brace(idx++);
  assert(offset->value() < inst->bitsize);
  assert(width->value() < inst->bitsize);
  uint32_t with_value = width->value();
  if (with_value == 0)
    with_value = 32;
  uint32_t hi = inst->bitsize - offset->value() - 1;
  uint32_t lo = hi - (with_value - 1);
  inst = bb->build_inst(Op::EXTRACT, inst, hi, lo);
  if (offwidth)
    *offwidth = bb->value_inst(offset->value() + with_value, 32);
  return {inst, idx};
}

void Parser::write_areg(Inst *reg, Inst *value)
{
  assert(reg->op == Op::REGISTER);
  assert(value->bitsize == 32);
  bb->build_inst(Op::WRITE, reg, value);
}

void Parser::write_dreg(Inst *reg, Inst *value)
{
  assert(reg->op == Op::REGISTER);
  assert(value->bitsize == 8 || value->bitsize == 16 || value->bitsize == 32);
  if (value->bitsize < 32)
    {
      Inst *orig = bb->build_inst(Op::READ, reg);
      Inst *high_part = bb->build_inst(Op::EXTRACT, orig, 31, value->bitsize);
      value = bb->build_inst(Op::CONCAT, high_part, value);
    }
  bb->build_inst(Op::WRITE, reg, value);
}

void Parser::write_freg(std::pair<Inst *, Inst *> reg, Inst *value)
{
  assert(value->bitsize == 64 || value->bitsize == 32);
  if (value->bitsize == 64)
    {
      bb->build_inst(Op::WRITE, reg.first, value);
      Inst *value32 = bb->build_inst(Op::FCHPREC, value, 32);
      bb->build_inst(Op::WRITE, reg.second, value32);
    }
  else
    {
      Inst *value64 = bb->build_inst(Op::FCHPREC, value, 64);
      bb->build_inst(Op::WRITE, reg.first, value64);
      bb->build_inst(Op::WRITE, reg.second, value);
    }
}

void Parser::set_xnzvc(Inst *x, Inst *n, Inst *z, Inst *v, Inst *c)
{
  if (x)
    bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::x], x);
  if (n)
    bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::n], n);
  if (z)
    bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::z], z);
  if (v)
    bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::v], v);
  if (c)
    bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::c], c);
}

// Set the condition flags so that:
//  X is unchanged.
//  N and Z are set according to inst.
//  V and C are set to 0.
void Parser::set_nz00(Inst *inst)
{
  Inst *zero = bb->value_inst(0, inst->bitsize);
  Inst *n = bb->build_inst(Op::SLT, inst, zero);
  Inst *z = bb->build_inst(Op::EQ, inst, zero);
  Inst *v = bb->value_inst(0, 1);
  Inst *c = bb->value_inst(0, 1);
  set_xnzvc(nullptr, n, z, v, c);
}

std::string_view Parser::token_string(const Token& tok)
{
  return std::string_view(&buf[tok.pos], tok.size);
}

std::string_view Parser::get_name(unsigned idx)
{
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::name)
    throw Parse_error("expected a name after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
  return std::string_view(&buf[tokens[idx].pos], tokens[idx].size);
}

void Parser::build_mem(const std::string& sym_name)
{
  assert(!rstate->sym_name2mem.contains(sym_name));
  if (!sym_name2data.contains(sym_name))
    throw Parse_error("unknown symbol " + sym_name, line_number);
  std::vector<Inst *>& data = sym_name2data.at(sym_name);

  Basic_block *entry_bb = rstate->entry_bb;
  Inst *id = rstate->next_local_mem_id();
  Inst *mem_size = entry_bb->value_inst(data.size(), module->ptr_offset_bits);
  Inst *flags = entry_bb->value_inst(MEM_CONST, 32);
  Inst *mem = entry_bb->build_inst(Op::MEMORY, id, mem_size, flags);

  assert(!rstate->sym_name2mem.contains(sym_name));
  rstate->sym_name2mem.insert({sym_name, mem});

  for (size_t i = 0; i < data.size(); i++)
    {
      Inst *off = entry_bb->value_inst(i, mem->bitsize);
      Inst *ptr = entry_bb->build_inst(Op::ADD, mem, off);
      entry_bb->build_inst(Op::STORE, ptr, data[i]);
    }
}

// Handle addresses of the form:
//  * (a0)
//  * -(a0)
//  * (a0)+
std::pair<Inst *, unsigned> Parser::get_addr_basic_indirect(unsigned idx, uint32_t access_bitsize)
{
  bool minus = false;
  if (is_kind(idx, Lexeme::minus))
    {
      minus = true;
      idx++;
    }
  get_left_paren(idx++);
  Inst *reg = get_areg(idx);
  Inst *inst = get_areg_value(idx++);
  if (minus)
    {
      Inst *offset = bb->value_inst(access_bitsize / 8, 32);
      inst = bb->build_inst(Op::SUB, inst, offset);
      write_areg(reg, inst);
    }
  get_right_paren(idx++);
  if (!minus && is_kind(idx, Lexeme::plus))
    {
      assert(!minus);
      Inst *offset = bb->value_inst(access_bitsize / 8, 32);
      write_areg(reg, bb->build_inst(Op::ADD, inst, offset));
      idx++;
    }

  return {inst, idx};
}

// Handle addresses such as:
//  * 0
//  * 0.w
//  * name + 16
//  * (name - 16)
//  * 4(a0)
//  * (-4,%a0)
//  * 1(%a1,%a0.l)
//  * (%a0,%d0.l)
//  * (%a0,%d0.l*4)
//  * wordlist+828(%a0.l*4)
std::pair<Inst *, unsigned> Parser::get_addr_other(unsigned idx)
{
  bool minus = false;
  if (is_kind(idx, Lexeme::minus))
    {
      minus = true;
      idx++;
    }
  Inst *value = nullptr;
  if (!minus && is_kind(idx, Lexeme::name))
    {
      std::string name = std::string(get_name(idx++));
      uint64_t offset = 0;
      if (sym_alias.contains(name))
	std::tie(name, offset) = sym_alias[name];
      if (!rstate->sym_name2mem.contains(name))
	build_mem(name);
      value = rstate->sym_name2mem[name];
      if (offset)
	value = bb->build_inst(Op::ADD, value, bb->value_inst(offset, 32));
      if (is_kind(idx, Lexeme::plus))
	{
	  idx++;
	  value = bb->build_inst(Op::ADD, value, get_hex_or_integer(idx++, 32));
	}
      else if (is_kind(idx, Lexeme::minus))
	{
	  idx++;
	  value = bb->build_inst(Op::SUB, value, get_hex_or_integer(idx++, 32));
	}
      if (!is_kind(idx, Lexeme::left_paren))
	return {value, idx};
    }
  else if (minus || is_kind(idx, Lexeme::hex) || is_kind(idx, Lexeme::integer))
    {
      value = get_hex_or_integer(idx++, 32);
      if (minus)
	{
	  value = bb->build_inst(Op::NEG, value);
	  minus = false;
	}
      if (is_kind(idx, Lexeme::name) && get_name(idx) == ".w")
	{
	  // Integer addresses may have a ".w" prefix if it fits in 16
	  // bits. Skip it, if present.
	  idx++;
	}
      if (!is_kind(idx, Lexeme::left_paren))
	return {value, idx};
    }
  get_left_paren(idx++);
  if (!value && !minus && is_kind(idx, Lexeme::name))
    {
      std::string name = std::string(get_name(idx++));
      uint64_t offset = 0;
      if (sym_alias.contains(name))
	std::tie(name, offset) = sym_alias[name];
      if (!rstate->sym_name2mem.contains(name))
	build_mem(name);
      value = rstate->sym_name2mem[name];
      if (offset)
	value = bb->build_inst(Op::ADD, value, bb->value_inst(offset, 32));
      if (is_kind(idx, Lexeme::plus))
	{
	  idx++;
	  value = bb->build_inst(Op::ADD, value, get_hex_or_integer(idx++, 32));
	}
      else if (is_kind(idx, Lexeme::minus))
	{
	  idx++;
	  value = bb->build_inst(Op::SUB, value, get_hex_or_integer(idx++, 32));
	}

      if (is_kind(idx, Lexeme::right_paren))
	{
	  get_right_paren(idx++);
	  return {value, idx};
	}
      get_comma(idx++);
    }
  else if (!value && !minus &&
	   (is_kind(idx, Lexeme::minus)
	     || is_kind(idx, Lexeme::hex) || is_kind(idx, Lexeme::integer)))
    {
      if (is_kind(idx, Lexeme::minus))
	{
	  minus = true;
	  idx++;
	}
      if (minus || is_kind(idx, Lexeme::hex) || is_kind(idx, Lexeme::integer))
	{
	  value = get_hex_or_integer(idx++, 32);
	  if (minus)
	    {
	      value = bb->build_inst(Op::NEG, value);
	      minus = false;
	    }
	}

      if (is_kind(idx, Lexeme::right_paren))
	{
	  get_right_paren(idx++);
	  return {value, idx};
	}
      get_comma(idx++);
    }

  Inst *inst;
  if (is_kind(idx, Lexeme::areg)
      && (is_kind(idx + 1, Lexeme::comma)
	  || is_kind(idx + 1, Lexeme::right_paren)))
    {
      inst = get_areg_value(idx++);
      if (value)
	inst = bb->build_inst(Op::ADD, inst, value);

      if (is_kind(idx, Lexeme::right_paren))
	{
	  get_right_paren(idx++);
	  return {inst, idx};
	}
      get_comma(idx++);
    }
  else
    {
      if (value)
	inst = value;
      else
	inst = bb->value_inst(0, 32);
    }

  if (is_kind(idx, Lexeme::areg))
    {
      get_areg(idx++);
      std::string suff = std::string(get_name(idx++));
      uint32_t bitsize;
      if (suff == ".l")
	bitsize = 32;
      else if (suff == ".w")
	bitsize = 16;
      else
	throw Parse_error("Expected a .l or .w suffix", line_number);
      Inst *val = get_areg_value(idx - 2, bitsize);
      if (bitsize < 32)
	val = bb->build_inst(Op::SEXT, val, 32);
      if (is_kind(idx, Lexeme::asterisk))
	{
	  idx++;
	  Inst *scale = get_integer(idx++, 32);
	  val = bb->build_inst(Op::MUL, val, scale);
	}
      inst = bb->build_inst(Op::ADD, inst, val);
    }
  else
    {
      get_dreg(idx++);
      std::string suff = std::string(get_name(idx++));
      uint32_t bitsize;
      if (suff == ".l")
	bitsize = 32;
      else if (suff == ".w")
	bitsize = 16;
      else
	throw Parse_error("Expected a .l or .w suffix", line_number);
      Inst *val = get_dreg_value(idx - 2, bitsize);
      if (bitsize < 32)
	val = bb->build_inst(Op::SEXT, val, 32);
      if (is_kind(idx, Lexeme::asterisk))
	{
	  idx++;
	  Inst *scale = get_integer(idx++, 32);
	  val = bb->build_inst(Op::MUL, val, scale);
	}
      inst = bb->build_inst(Op::ADD, inst, val);
    }
  get_right_paren(idx++);
  return {inst, idx};
}

std::pair<Inst *, unsigned> Parser::get_addr(unsigned idx, uint32_t access_bitsize)
{
  if ((is_kind(idx, Lexeme::left_paren)
       && is_kind(idx + 1, Lexeme::areg)
       && is_kind(idx + 2, Lexeme::right_paren))
      || (is_kind(idx, Lexeme::minus) && is_kind(idx + 1, Lexeme::left_paren)))
    return get_addr_basic_indirect(idx, access_bitsize);

  if (is_kind(idx, Lexeme::name)
      || is_kind(idx, Lexeme::minus)
      || is_kind(idx, Lexeme::integer)
      || is_kind(idx, Lexeme::hex)
      || is_kind(idx, Lexeme::left_paren))
    return get_addr_other(idx);

  throw Parse_error("expected an address", line_number);
}

std::pair<Inst *, unsigned> Parser::get_imm(unsigned idx, uint32_t bitsize)
{
  get_hash(idx++);
  Inst *arg;
  if (is_kind(idx, Lexeme::name))
    std::tie(arg, idx) = get_addr_other(idx);
  else
    arg = get_hex_or_integer(idx++, bitsize);
  if (arg->bitsize > bitsize)
    arg = bb->build_trunc(arg, bitsize);
  return {arg, idx};
}

Basic_block *Parser::get_bb(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::label)
    throw Parse_error("expected a label instead of "
		      + std::string(token_string(tokens[idx])), line_number);
  std::string_view label(&buf[tokens[idx].pos], tokens[idx].size);
  auto I = label2bb.find(label);
  if (I != label2bb.end())
    return I->second;
  Basic_block *new_bb = func->build_bb();
  label2bb.insert({label, new_bb});
  return new_bb;
}

Basic_block *Parser::get_bb_def(unsigned idx)
{
  if (tokens.size() <= idx)
    throw Parse_error("expected more arguments", line_number);
  if (tokens[idx].kind != Lexeme::label_def)
    throw Parse_error("expected a label instead of "
		      + std::string(token_string(tokens[idx])), line_number);
  assert(tokens[idx].size > 0
	 && buf[tokens[idx].pos + tokens[idx].size - 1] == ':');
  std::string_view label(&buf[tokens[idx].pos], tokens[idx].size - 1);
  auto I = label2bb.find(label);
  if (I != label2bb.end())
    return I->second;
  Basic_block *new_bb = func->build_bb();
  label2bb.insert({label, new_bb});
  return new_bb;
}

void Parser::get_comma(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::comma)
    throw Parse_error("expected a ',' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_plus(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::plus)
    throw Parse_error("expected a '+' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_colon(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::colon)
    throw Parse_error("expected a ':' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_hash(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::hash)
    throw Parse_error("expected a '#' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_left_brace(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::left_brace)
    throw Parse_error("expected a '{' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_right_brace(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::right_brace)
    throw Parse_error("expected a '}' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_left_paren(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::left_paren)
    throw Parse_error("expected a '(' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_right_paren(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() <= idx || tokens[idx].kind != Lexeme::right_paren)
    throw Parse_error("expected a ')' after "
		      + std::string(token_string(tokens[idx - 1])),
		      line_number);
}

void Parser::get_end_of_line(unsigned idx)
{
  assert(idx > 0);
  if (tokens.size() > idx)
    throw Parse_error("expected end of line after "
		      + std::string(token_string(tokens[idx - 1])),
				    line_number);
}

Inst *Parser::gen_ffs(Inst *arg)
{
  Inst *inst = bb->value_inst(0, 32);
  for (int i = arg->bitsize - 1; i >= 0; i--)
    {
      Inst *bit = bb->build_extract_bit(arg, i);
      Inst *val = bb->value_inst(i + 1, 32);
      inst = bb->build_inst(Op::ITE, bit, val, inst);
    }
  return inst;
}

Inst *Parser::build_cond(Cond_code cc)
{
  switch (cc)
    {
    case Cond_code::CC:
      {
	Inst *c = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::c]);
	return bb->build_inst(Op::NOT, c);
      }
    case Cond_code::CS:
      return bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::c]);
    case Cond_code::EQ:
      return bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
    case Cond_code::GE:
      {
	Inst *n = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::n]);
	Inst *not_n = bb->build_inst(Op::NOT, n);
	Inst *v = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::v]);
	Inst *not_v = bb->build_inst(Op::NOT, v);
	Inst *cond1 = bb->build_inst(Op::AND, n, v);
	Inst *cond2 = bb->build_inst(Op::AND, not_n, not_v);
	return bb->build_inst(Op::OR, cond1, cond2);
      }
    case Cond_code::GT:
      {
	Inst *ge = build_cond(Cond_code::GE);
	Inst *ne = build_cond(Cond_code::NE);
	return bb->build_inst(Op::AND, ge, ne);
      }
    case Cond_code::HI:
      {
	Inst *cc = build_cond(Cond_code::CC);
	Inst *ne = build_cond(Cond_code::NE);
	return bb->build_inst(Op::AND, cc, ne);
      }
    case Cond_code::LE:
      {
	Inst *lt = build_cond(Cond_code::LT);
	Inst *eq = build_cond(Cond_code::EQ);
	return bb->build_inst(Op::OR, lt, eq);
      }
    case Cond_code::LS:
      {
	Inst *cs = build_cond(Cond_code::CS);
	Inst *eq = build_cond(Cond_code::EQ);
	return bb->build_inst(Op::OR, cs, eq);
      }
    case Cond_code::LT:
      {
	Inst *n = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::n]);
	Inst *not_n = bb->build_inst(Op::NOT, n);
	Inst *v = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::v]);
	Inst *not_v = bb->build_inst(Op::NOT, v);
	Inst *cond1 = bb->build_inst(Op::AND, n, not_v);
	Inst *cond2 = bb->build_inst(Op::AND, not_n, v);
	return bb->build_inst(Op::OR, cond1, cond2);
      }
    case Cond_code::MI:
      return bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::n]);
    case Cond_code::NE:
      {
	Inst *z = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
	return bb->build_inst(Op::NOT, z);
      }
    case Cond_code::PL:
      {
	Inst *n = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::n]);
	return bb->build_inst(Op::NOT, n);
      }
    case Cond_code::VC:
      {
	Inst *v = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::v]);
	return bb->build_inst(Op::NOT, v);
      }
    case Cond_code::VS:
      return bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::v]);
    case Cond_code::F:
      return bb->value_inst(0, 1);
    case Cond_code::T:
      return bb->value_inst(1, 1);
    }

  throw Parse_error("unhandled condition code", line_number);
}

void Parser::process_binary_bitwise(Op op, uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  Inst *ptr = nullptr;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::dreg))
    arg2 = get_dreg_value(idx++, bitsize);
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(op, arg1, arg2);

  set_nz00(res);

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_add(uint32_t bitsize, bool is_addx)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    arg1 = get_areg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  Inst *ptr = nullptr;
  unsigned dest_idx = idx;
  bool update_cc = true;
  if (is_kind(idx, Lexeme::dreg))
    arg2 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    {
      update_cc = false;
      arg2 = get_areg_value(idx++, 32);
      if (bitsize < 32)
	{
	  arg1 = bb->build_inst(Op::SEXT, arg1, 32);
	  bitsize = 32;
	}
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(Op::ADD, arg2, arg1);
  if (is_addx)
    {
      Inst *x = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::x]);
      x = bb->build_inst(Op::ZEXT, x, res->bitsize);
      res = bb->build_inst(Op::ADD, res, x);
    }

  if (update_cc)
    {
      // Extract the sign bits for the values.
      Inst *sm = bb->build_extract_bit(arg1, bitsize - 1);
      Inst *not_sm = bb->build_inst(Op::NOT, sm);
      Inst *dm = bb->build_extract_bit(arg2, bitsize - 1);
      Inst *not_dm = bb->build_inst(Op::NOT, dm);

      Inst *rm = bb->build_extract_bit(res, bitsize - 1);
      Inst *not_rm = bb->build_inst(Op::NOT, rm);

      Inst *zero = bb->value_inst(0, bitsize);
      Inst *n = rm;
      Inst *z;
      if (is_addx)
	{
	  Inst *eq = bb->build_inst(Op::EQ, res, zero);
	  z = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
	  z = bb->build_inst(Op::AND, z, eq);
	}
      else
	z = bb->build_inst(Op::EQ, res, zero);

      // V = (Sm & Dm & !Rm) | (!Sm & !Dm & Rm)
      Inst *v1 =
	bb->build_inst(Op::AND, bb->build_inst(Op::AND, sm, dm), not_rm);
      Inst *v2 =
	bb->build_inst(Op::AND, bb->build_inst(Op::AND, not_sm, not_dm), rm);
      Inst *v = bb->build_inst(Op::OR, v1, v2);

      // C = (Sm & Dm) | (!Rm & Dm) | (Sm & !Rm)
      Inst *c1 = bb->build_inst(Op::AND, sm, dm);
      Inst *c2 = bb->build_inst(Op::AND, not_rm, dm);
      Inst *c3 = bb->build_inst(Op::AND, sm, not_rm);
      Inst *c = bb->build_inst(Op::OR, bb->build_inst(Op::OR, c1, c2), c3);

      Inst *x = c;
      set_xnzvc(x, n, z, v, c);
    }

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else if (is_kind(idx, Lexeme::areg))
    write_dreg(get_areg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_sub(uint32_t bitsize, bool is_subx)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    arg1 = get_areg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  Inst *ptr = nullptr;
  unsigned dest_idx = idx;
  bool update_cc = true;
  if (is_kind(idx, Lexeme::dreg))
    arg2 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    {
      update_cc = false;
      arg2 = get_areg_value(idx++, 32);
      if (bitsize < 32)
	{
	  arg1 = bb->build_inst(Op::SEXT, arg1, 32);
	  bitsize = 32;
	}
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(Op::SUB, arg2, arg1);
  if (is_subx)
    {
      Inst *x = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::x]);
      x = bb->build_inst(Op::ZEXT, x, res->bitsize);
      res = bb->build_inst(Op::SUB, res, x);
    }

  if (update_cc)
    {
      // Extract the sign bits for the values.
      Inst *sm = bb->build_extract_bit(arg1, bitsize - 1);
      Inst *not_sm = bb->build_inst(Op::NOT, sm);
      Inst *dm = bb->build_extract_bit(arg2, bitsize - 1);
      Inst *not_dm = bb->build_inst(Op::NOT, dm);

      Inst *rm = bb->build_extract_bit(res, bitsize - 1);
      Inst *not_rm = bb->build_inst(Op::NOT, rm);

      Inst *zero = bb->value_inst(0, bitsize);
      Inst *n = rm;
      Inst *z;
      if (is_subx)
	{
	  Inst *eq = bb->build_inst(Op::EQ, res, zero);
	  z = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
	  z = bb->build_inst(Op::AND, z, eq);
	}
      else
	z = bb->build_inst(Op::EQ, res, zero);

      // V = (!Sm & Dm & !Rm) | (Sm & !Dm & Rm)
      Inst *v1 =
	bb->build_inst(Op::AND, bb->build_inst(Op::AND, not_sm, dm), not_rm);
      Inst *v2 =
	bb->build_inst(Op::AND, bb->build_inst(Op::AND, sm, not_dm), rm);
      Inst *v = bb->build_inst(Op::OR, v1, v2);

      // C = (Sm & !Dm) | (Rm & !Dm) | (Sm & Rm)
      Inst *c1 = bb->build_inst(Op::AND, sm, not_dm);
      Inst *c2 = bb->build_inst(Op::AND, rm, not_dm);
      Inst *c3 = bb->build_inst(Op::AND, sm, rm);
      Inst *c = bb->build_inst(Op::OR, bb->build_inst(Op::OR, c1, c2), c3);

      Inst *x = c;
      set_xnzvc(x, n, z, v, c);
    }

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else if (is_kind(idx, Lexeme::areg))
    write_dreg(get_areg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_mul(uint32_t bitsize, bool is_signed)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  Inst *ptr = nullptr;
  bool returns_64_bits = false;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg2 = get_dreg_value(idx++, bitsize);
      if (bitsize == 32 && is_kind(idx, Lexeme::colon))
	{
	  idx++;
	  returns_64_bits = true;
	  arg2 = get_dreg_value(idx++, bitsize);
	}
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *warg1;
  Inst *warg2;
  if (is_signed)
    {
      warg1 = bb->build_inst(Op::SEXT, arg1, 2 * bitsize);
      warg2 = bb->build_inst(Op::SEXT, arg2, 2 * bitsize);
    }
  else
    {
      warg1 = bb->build_inst(Op::ZEXT, arg1, 2 * bitsize);
      warg2 = bb->build_inst(Op::ZEXT, arg2, 2 * bitsize);
    }

  Inst *res = bb->build_inst(Op::MUL, warg2, warg1);
  Inst *res_hi = bb->build_inst(Op::EXTRACT, res, 2 * bitsize - 1, bitsize);
  Inst *res_lo = bb->build_inst(Op::EXTRACT, res, bitsize - 1, 0);
  if (bitsize == 32 && !returns_64_bits)
    res = bb->build_trunc(res, 32);

  Inst *zero = bb->value_inst(0, res->bitsize);
  Inst *n = bb->build_inst(Op::SLT, res, zero);
  Inst *z = bb->build_inst(Op::EQ, res, zero);
  Inst *v;
  if (bitsize == 16 || returns_64_bits)
    v = bb->value_inst(0, 1);
  else if (is_signed)
    v = bb->build_inst(Op::SMUL_OVERFLOW, arg1, arg2);
  else
    v = bb->build_inst(Op::NE, res_hi, bb->value_inst(0, bitsize));
  Inst *c = bb->value_inst(0, 1);
  set_xnzvc(nullptr, n, z, v, c);

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    {
      if (returns_64_bits)
	{
	  write_dreg(get_dreg(idx++), res_hi);
	  get_colon(idx++);
	  write_dreg(get_dreg(idx++), res_lo);
	}
      else
	write_dreg(get_dreg(idx++), res);
    }
  else if (is_kind(idx, Lexeme::areg))
    write_dreg(get_areg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_fbinary(Op op, uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::freg))
    arg1 = get_freg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  Inst *ptr = nullptr;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::freg))
    arg2 = get_freg_value(idx++, bitsize);
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(op, arg2, arg1);

  idx = dest_idx;
  if (is_kind(idx, Lexeme::freg))
    write_freg(get_freg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_shift(Op op, uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg1 = get_dreg_value(idx++, bitsize);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 6), bitsize);
    }
  else
    {
      get_hash(idx++);
      if (is_kind(idx, Lexeme::name))
	std::tie(arg1, idx) = get_addr(idx, bitsize);
      else
	arg1 = get_hex_or_integer(idx++, bitsize);
    }
  get_comma(idx++);

  Inst *arg2;
  unsigned dest_idx = idx;
  arg2 = get_dreg_value(idx++, bitsize);
  get_end_of_line(idx);

  Inst *res = bb->build_inst(op, arg2, arg1);

  Inst *b0 = bb->value_inst(0, 1);
  Inst *x = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::x]);
  Inst *c;
  if (op == Op::SHL)
    {
      Inst *shift = bb->build_inst(Op::ZEXT, arg1, arg1->bitsize + 1);
      x = bb->build_inst(Op::CONCAT, x, res);
      x = bb->build_inst(op, x, shift);
      x = bb->build_extract_bit(x, x->bitsize - 1);
      c = bb->build_inst(Op::CONCAT, b0, res);
      c = bb->build_inst(op, c, shift);
      c = bb->build_extract_bit(c, c->bitsize - 1);
    }
  else
    {
      Inst *shift = bb->build_inst(Op::ZEXT, arg1, arg1->bitsize + 1);
      x = bb->build_inst(Op::CONCAT, x, res);
      x = bb->build_inst(op, shift, x);
      x = bb->build_extract_bit(x, 0);
      c = bb->build_inst(Op::CONCAT, res, b0);
      c = bb->build_inst(op, c, shift);
      c = bb->build_extract_bit(c, 0);
    }
  Inst *zero = bb->value_inst(0, bitsize);
  Inst *n = bb->build_extract_bit(res, bitsize - 1);
  Inst *z = bb->build_inst(Op::EQ, res, zero);
  Inst *v = bb->value_inst(0, 1);
  set_xnzvc(x, n, z, v, c);

  idx = dest_idx;
  write_dreg(get_dreg(idx++), res);
}

void Parser::process_rol(uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else
    {
      get_hash(idx++);
      if (is_kind(idx, Lexeme::name))
	std::tie(arg1, idx) = get_addr(idx, bitsize);
      else
	arg1 = get_hex_or_integer(idx++, bitsize);
    }
  get_comma(idx++);

  Inst *arg2;
  unsigned dest_idx = idx;
  arg2 = get_dreg_value(idx++, bitsize);
  get_end_of_line(idx);

  arg1 = bb->build_trunc(arg1, std::bit_width(bitsize - 1));
  Inst *shift = bb->build_inst(Op::ZEXT, arg1, 2 * bitsize);
  arg2 = bb->build_inst(Op::CONCAT, arg2, arg2);
  Inst *res = bb->build_inst(Op::SHL, arg2, shift);
  res = bb->build_inst(Op::EXTRACT, res, 2 * bitsize - 1, bitsize);

  Inst *b0 = bb->value_inst(0, 1);
  Inst *is_shift_zero =
    bb->build_inst(Op::EQ, arg1, bb->value_inst(0, arg1->bitsize));
  Inst *c = bb->build_extract_bit(res, 0);
  c = bb->build_inst(Op::ITE, is_shift_zero, b0, c);
  Inst *zero = bb->value_inst(0, bitsize);
  Inst *n = bb->build_extract_bit(res, bitsize - 1);
  Inst *z = bb->build_inst(Op::EQ, res, zero);
  Inst *v = bb->value_inst(0, 1);
  set_xnzvc(nullptr, n, z, v, c);

  idx = dest_idx;
  write_dreg(get_dreg(idx++), res);
}

void Parser::process_ror(uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else
    {
      get_hash(idx++);
      if (is_kind(idx, Lexeme::name))
	std::tie(arg1, idx) = get_addr(idx, bitsize);
      else
	arg1 = get_hex_or_integer(idx++, bitsize);
    }
  get_comma(idx++);

  Inst *arg2;
  unsigned dest_idx = idx;
  arg2 = get_dreg_value(idx++, bitsize);
  get_end_of_line(idx);

  arg1 = bb->build_trunc(arg1, std::bit_width(bitsize - 1));
  Inst *shift = bb->build_inst(Op::ZEXT, arg1, 2 * bitsize);
  arg2 = bb->build_inst(Op::CONCAT, arg2, arg2);
  Inst *res = bb->build_inst(Op::LSHR, arg2, shift);
  res = bb->build_inst(Op::EXTRACT, res, bitsize - 1, 0);

  Inst *b0 = bb->value_inst(0, 1);
  Inst *is_shift_zero =
    bb->build_inst(Op::EQ, arg1, bb->value_inst(0, arg1->bitsize));
  Inst *c = bb->build_extract_bit(res, bitsize - 1);
  c = bb->build_inst(Op::ITE, is_shift_zero, b0, c);
  Inst *zero = bb->value_inst(0, bitsize);
  Inst *n = bb->build_extract_bit(res, bitsize - 1);
  Inst *z = bb->build_inst(Op::EQ, res, zero);
  Inst *v = bb->value_inst(0, 1);
  set_xnzvc(nullptr, n, z, v, c);

  idx = dest_idx;
  write_dreg(get_dreg(idx++), res);
}

void Parser::process_clr(uint32_t bitsize)
{
  Inst *zero = bb->value_inst(0, bitsize);
  if (is_kind(1, Lexeme::dreg))
    {
      Inst *dest = get_dreg(1);
      get_end_of_line(2);

      write_dreg(dest, zero);
    }
  else
    {
      auto [ptr, idx] = get_addr(1, bitsize);
      bb->build_inst(Op::STORE_BE, ptr, zero);
      get_end_of_line(idx);
    }

  Inst *n = bb->value_inst(0, 1);
  Inst *z = bb->value_inst(1, 1);
  Inst *v = bb->value_inst(0, 1);
  Inst *c = bb->value_inst(0, 1);
  set_xnzvc(nullptr, n, z, v, c);
}

void Parser::process_cmp(uint32_t bitsize)
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    arg1 = get_areg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(arg1, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg1 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  Inst *arg2;
  if (is_kind(idx, Lexeme::dreg))
    arg2 = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    {
      arg2 = get_areg_value(idx++, 32);
      if (bitsize < 32)
	{
	  arg1 = bb->build_inst(Op::SEXT, arg1, 32);
	  bitsize = 32;
	}
    }
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(Op::SUB, arg2, arg1);

  // Extract the sign bits for the values.
  Inst *sm = bb->build_extract_bit(arg1, bitsize - 1);
  Inst *not_sm = bb->build_inst(Op::NOT, sm);
  Inst *dm = bb->build_extract_bit(arg2, bitsize - 1);
  Inst *not_dm = bb->build_inst(Op::NOT, dm);
  Inst *rm = bb->build_extract_bit(res, bitsize - 1);
  Inst *not_rm = bb->build_inst(Op::NOT, rm);

  Inst *n = rm;
  Inst *z = bb->build_inst(Op::EQ, arg1, arg2);
  Inst *v1 =
    bb->build_inst(Op::AND, bb->build_inst(Op::AND, not_sm, dm), not_rm);
  Inst *v2 =
    bb->build_inst(Op::AND, bb->build_inst(Op::AND, sm, not_dm), rm);
  Inst *v = bb->build_inst(Op::OR, v1, v2);
  Inst *c1 = bb->build_inst(Op::AND, sm, not_dm);
  Inst *c2 = bb->build_inst(Op::AND, rm, not_dm);
  Inst *c3 = bb->build_inst(Op::AND, sm, rm);
  Inst *c = bb->build_inst(Op::OR, bb->build_inst(Op::OR, c1, c2), c3);

  set_xnzvc(nullptr, n, z, v, c);
}

void Parser::process_exg()
{
  Inst *reg1 = get_reg(1);
  Inst *value1 = get_reg_value(1);
  get_comma(2);
  Inst *reg2 = get_reg(3);
  Inst *value2 = get_reg_value(3);
  get_end_of_line(4);

  bb->build_inst(Op::WRITE, reg1, value2);
  bb->build_inst(Op::WRITE, reg2, value1);
}

void Parser::process_ext(uint32_t src_bitsize, uint32_t dest_bitsize)
{
  Inst *dest = get_dreg(1);
  Inst *arg = get_dreg_value(1, src_bitsize);
  get_end_of_line(2);

  set_nz00(arg);

  Inst *res = bb->build_inst(Op::SEXT, arg, dest_bitsize);
  write_dreg(dest, res);
}

void Parser::process_fmove(uint32_t bitsize)
{
  Inst *value;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::freg))
    value = get_freg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::dreg))
    value = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(value, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  if (is_kind(idx, Lexeme::freg))
    {
      std::pair<Inst *, Inst *> dest = get_freg(idx++);
      get_end_of_line(idx);

      write_freg(dest, value);
    }
  else if (is_kind(idx, Lexeme::dreg))
    {
      Inst *dest = get_dreg(idx++);
      get_end_of_line(idx);

      write_dreg(dest, value);
    }
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      bb->build_inst(Op::STORE_BE, ptr, value);
      get_end_of_line(idx);
    }
}

void Parser::process_jcc(Cond_code cc)
{
  Basic_block *true_bb = get_bb(1);
  get_end_of_line(2);

  Inst *cond = build_cond(cc);
  Basic_block *false_bb = func->build_bb();
  bb->build_br_inst(cond, true_bb, false_bb);
  bb = false_bb;
}

void Parser::process_jra()
{
  Basic_block *dest_bb = get_bb(1);
  get_end_of_line(2);

  bb->build_br_inst(dest_bb);
  bb = nullptr;
}

void Parser::process_dbra()
{
  Inst *arg = get_dreg_value(1, 16);
  get_comma(2);
  Basic_block *true_bb = get_bb(3);
  get_end_of_line(4);

  Inst *zero = bb->value_inst(0, 16);
  Inst *one = bb->value_inst(1, 16);
  Inst *cond = bb->build_inst(Op::NE, arg, zero);
  Inst *res = bb->build_inst(Op::SUB, arg, one);
  write_dreg(get_dreg(1), res);
  Basic_block *false_bb = func->build_bb();
  bb->build_br_inst(cond, true_bb, false_bb);
  bb = false_bb;
}

void Parser::process_rts()
{
  get_end_of_line(1);

  bb->build_br_inst(rstate->return_bb);
  bb = nullptr;
}

void Parser::process_trap()
{
  get_hash(1);
  get_hex_or_integer(2, 32);
  get_end_of_line(3);

  bb->build_inst(Op::UB, bb->value_inst(1, 1));
  bb->build_br_inst(rstate->return_bb);
  bb = nullptr;
}

void Parser::process_nop()
{
  get_end_of_line(1);
}

void Parser::process_swap()
{
  Inst *arg = get_dreg_value(1);
  get_end_of_line(2);

  Inst *arg_hi = bb->build_inst(Op::EXTRACT, arg, 31, 16);
  Inst *arg_lo = bb->build_trunc(arg, 16);
  Inst *res = bb->build_inst(Op::CONCAT, arg_lo, arg_hi);

  set_nz00(res);

  write_dreg(get_dreg(1), res);
}

void Parser::process_bfext(Op op)
{
  auto [arg1, idx] = get_bitfield_value(1);
  get_comma(idx++);
  set_nz00(arg1);
  write_dreg(get_dreg(idx++), bb->build_inst(op, arg1, 32));
  get_end_of_line(idx++);
}

void Parser::process_bfffo()
{
  Inst *offwidth;
  auto [arg1, idx] = get_bitfield_value(1, &offwidth);
  get_comma(idx++);
  Inst *dest = get_dreg(idx++);
  get_end_of_line(idx++);

  set_nz00(arg1);
  Inst *z = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
  Inst *res = gen_clz(bb, arg1);
  res = bb->build_inst(Op::ITE, z, offwidth, res);
  write_dreg(dest, res);
}

void Parser::process_bftst()
{
  auto [arg1, idx] = get_bitfield_value(1);
  set_nz00(arg1);
  get_end_of_line(idx++);
}

void Parser::process_bchg()
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, 32);
  else
    std::tie(arg1, idx) = get_imm(idx, 32);
  get_comma(idx++);
  Inst *ptr = nullptr;
  Inst *arg2;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg2 = get_dreg_value(idx++, 32);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 5), 32);
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, 8);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, 1);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 3), 8);
    }

  Inst *z = bb->build_trunc(bb->build_inst(Op::LSHR, arg2, arg1), 1);
  z = bb->build_inst(Op::NOT, z);
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::z], z);

  Inst *res = bb->value_inst(1, arg1->bitsize);
  res = bb->build_inst(Op::SHL, res, arg1);
  res = bb->build_inst(Op::XOR, arg2, res);

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_bclr()
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, 32);
  else
    std::tie(arg1, idx) = get_imm(idx, 32);
  get_comma(idx++);
  Inst *ptr = nullptr;
  Inst *arg2;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg2 = get_dreg_value(idx++, 32);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 5), 32);
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, 8);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, 1);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 3), 8);
    }

  Inst *z = bb->build_trunc(bb->build_inst(Op::LSHR, arg2, arg1), 1);
  z = bb->build_inst(Op::NOT, z);
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::z], z);

  Inst *res = bb->value_inst(1, arg1->bitsize);
  res = bb->build_inst(Op::SHL, res, arg1);
  res = bb->build_inst(Op::AND, arg2, bb->build_inst(Op::NOT, res));

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_bset()
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, 32);
  else
    std::tie(arg1, idx) = get_imm(idx, 32);
  get_comma(idx++);
  Inst *ptr = nullptr;
  Inst *arg2;
  unsigned dest_idx = idx;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg2 = get_dreg_value(idx++, 32);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 5), 32);
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, 8);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, 1);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 3), 8);
    }

  Inst *z = bb->build_trunc(bb->build_inst(Op::LSHR, arg2, arg1), 1);
  z = bb->build_inst(Op::NOT, z);
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::z], z);

  Inst *res = bb->value_inst(1, arg1->bitsize);
  res = bb->build_inst(Op::SHL, res, arg1);
  res = bb->build_inst(Op::OR, arg2, res);

  idx = dest_idx;
  if (is_kind(idx, Lexeme::dreg))
    write_dreg(get_dreg(idx++), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_btst()
{
  Inst *arg1;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg1 = get_dreg_value(idx++, 32);
  else
    std::tie(arg1, idx) = get_imm(idx, 32);
  get_comma(idx++);
  Inst *ptr = nullptr;
  Inst *arg2;
  if (is_kind(idx, Lexeme::dreg))
    {
      arg2 = get_dreg_value(idx++, 32);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 5), 32);
    }
  else
    {
      std::tie(ptr, idx) = get_addr(idx, 8);
      arg2 = bb->build_inst(Op::LOAD_BE, ptr, 1);
      arg1 = bb->build_inst(Op::ZEXT, bb->build_trunc(arg1, 3), 8);
    }

  Inst *z = bb->build_trunc(bb->build_inst(Op::LSHR, arg2, arg1), 1);
  z = bb->build_inst(Op::NOT, z);
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::z], z);
}

void Parser::process_lea()
{
  auto [ptr, idx] = get_addr(1, 32);
  get_comma(idx++);
  Inst *dest = get_areg(idx++);
  get_end_of_line(idx);

  write_dreg(dest, ptr);
}

void Parser::process_pea()
{
  Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
  sp = bb->build_inst(Op::SUB, sp, bb->value_inst(4, 32));
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::a7], sp);

  auto [ptr, idx] = get_addr(1, 32);
  get_end_of_line(idx);

  bb->build_inst(Op::STORE_BE, sp, ptr);
}

void Parser::process_link()
{
  Inst *arg1_reg = get_areg(1);
  Inst *arg1 = get_areg_value(1, 32);
  get_comma(2);
  auto [arg2, idx] = get_imm(3, 32);
  get_end_of_line(idx);

  // SP - 4 -> SP
  Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
  sp = bb->build_inst(Op::ADD, sp, bb->value_inst(-4, 32));

  // An -> (SP)
  bb->build_inst(Op::STORE_BE, sp, arg1);

  // SP -> An
  bb->build_inst(Op::WRITE, arg1_reg, sp);

  // SP + d_n -> SP
  sp = bb->build_inst(Op::ADD, sp, arg2);
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::a7], sp);
}

void Parser::process_unlk()
{
  Inst *arg_reg = get_areg(1);
  Inst *arg = get_areg_value(1, 32);
  get_end_of_line(2);

  Inst *inst = bb->build_inst(Op::LOAD_BE, arg, 4);
  bb->build_inst(Op::WRITE, arg_reg, inst);

  Inst *sp = bb->build_inst(Op::ADD, arg, bb->value_inst(4, 32));
  bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::a7], sp);
}

void Parser::process_move(uint32_t bitsize)
{
  Inst *value;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    value = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    value = get_areg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::hash))
    std::tie(value, idx) = get_imm(idx, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_comma(idx++);

  if (!is_kind(idx, Lexeme::areg))
    set_nz00(value);

  if (is_kind(idx, Lexeme::dreg))
    {
      Inst *dest = get_dreg(idx++);
      get_end_of_line(idx);

      write_dreg(dest, value);
    }
  else if (is_kind(idx, Lexeme::areg))
    {
      Inst *dest = get_areg(idx++);
      get_end_of_line(idx);

      if (bitsize < 32)
	value = bb->build_inst(Op::SEXT, value, 32);
      write_areg(dest, value);
    }
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      bb->build_inst(Op::STORE_BE, ptr, value);
      get_end_of_line(idx);
    }
}

void Parser::process_movem_load(uint32_t bitsize)
{
  if (is_postincrement(1))
    {
      get_left_paren(1);
      get_areg(2);
      get_right_paren(3);
      get_plus(4);
      get_comma(5);
      auto [inst, idx] = get_imm(6);
      get_end_of_line(idx);
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (1 << i))
	    {
	      auto [ptr, _] = get_addr(1, bitsize);
	      Inst *value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
	      Inst *reg = rstate->registers[M68kRegIdx::d0 + i];
	      if (bitsize < 32)
		value = bb->build_inst(Op::SEXT, value, 32);
	      bb->build_inst(Op::WRITE, reg, value);
	    }
	}
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (0x100 << i))
	    {
	      auto [ptr, _] = get_addr(1, bitsize);
	      Inst *value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
	      Inst *reg = rstate->registers[M68kRegIdx::a0 + i];
	      if (bitsize < 32)
		value = bb->build_inst(Op::SEXT, value, 32);
	      bb->build_inst(Op::WRITE, reg, value);
	    }
	}
    }
  else
    {
      auto [ptr, idx] = get_addr(1, bitsize);
      get_comma(idx++);
      Inst *inst;
      std::tie(inst, idx) = get_imm(idx++);
      get_end_of_line(idx);

      Inst *increment = bb->value_inst(bitsize / 8, 32);
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (1 << i))
	    {
	      Inst *value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
	      Inst *reg = rstate->registers[M68kRegIdx::d0 + i];
	      if (bitsize < 32)
		value = bb->build_inst(Op::SEXT, value, 32);
	      bb->build_inst(Op::WRITE, reg, value);
	      ptr = bb->build_inst(Op::ADD, ptr, increment);
	    }
	}
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (0x100 << i))
	    {
	      Inst *value = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
	      Inst *reg = rstate->registers[M68kRegIdx::a0 + i];
	      if (bitsize < 32)
		value = bb->build_inst(Op::SEXT, value, 32);
	      bb->build_inst(Op::WRITE, reg, value);
	      ptr = bb->build_inst(Op::ADD, ptr, increment);
	    }
	}
    }
}

void Parser::process_movem_store(uint32_t bitsize)
{
  auto [inst, idx] = get_imm(1);
  assert(inst->value() < 0x10000);
  get_comma(idx++);
  if (is_predecrement(idx))
    {
      unsigned next_idx = idx;
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (1 << i))
	    {
	      Inst *reg = rstate->registers[M68kRegIdx::a0 + 7 - i];
	      Inst *value = bb->build_inst(Op::READ, reg);
	      value = bb->build_trunc(value, bitsize);
	      Inst *ptr;
	      std::tie(ptr, next_idx) = get_addr(idx, bitsize);
	      bb->build_inst(Op::STORE_BE, ptr, value);
	    }
	}
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (0x100 << i))
	    {
	      Inst *reg = rstate->registers[M68kRegIdx::d0 + 7 - i];
	      Inst *value = bb->build_inst(Op::READ, reg);
	      value = bb->build_trunc(value, bitsize);
	      Inst *ptr;
	      std::tie(ptr, next_idx) = get_addr(idx, bitsize);
	      bb->build_inst(Op::STORE_BE, ptr, value);
	    }
	}
      get_end_of_line(next_idx);
    }
  else
    {
      auto [ptr, next_idx] = get_addr(idx, bitsize);
      get_end_of_line(next_idx);

      Inst *increment = bb->value_inst(bitsize / 8, 32);
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (1 << i))
	    {
	      Inst *reg = rstate->registers[M68kRegIdx::d0 + i];
	      Inst *value = bb->build_inst(Op::READ, reg);
	      value = bb->build_trunc(value, bitsize);
	      bb->build_inst(Op::STORE_BE, ptr, value);
	      ptr = bb->build_inst(Op::ADD, ptr, increment);
	    }
	}
      for (int i = 0; i < 8; i++)
	{
	  if (inst->value() & (0x100 << i))
	    {
	      Inst *reg = rstate->registers[M68kRegIdx::a0 + i];
	      Inst *value = bb->build_inst(Op::READ, reg);
	      value = bb->build_trunc(value, bitsize);
	      bb->build_inst(Op::STORE_BE, ptr, value);
	      ptr = bb->build_inst(Op::ADD, ptr, increment);
	    }
	}
    }
}

void Parser::process_movem(uint32_t bitsize)
{
  if (is_kind(1, Lexeme::hash))
    process_movem_store(bitsize);
  else
    process_movem_load(bitsize);
}

void Parser::process_moveq()
{
  get_hash(1);
  Inst *value = get_hex_or_integer(2, 8);
  get_comma(3);
  Inst *dest = get_dreg(4);
  get_end_of_line(5);

  set_nz00(value);

  write_dreg(dest, bb->build_inst(Op::SEXT, value, 32));
}

void Parser::process_neg(uint32_t bitsize, bool is_negx)
{
  Inst *arg;
  Inst *ptr = nullptr;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg = get_dreg_value(idx++, bitsize);
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(Op::NEG, arg);
  if (is_negx)
    {
      Inst *x = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::x]);
      x = bb->build_inst(Op::ZEXT, x, res->bitsize);
      res = bb->build_inst(Op::SUB, res, x);
    }

  // Extract the sign bits for the values.
  Inst *dm = bb->build_extract_bit(arg, bitsize - 1);
  Inst *rm = bb->build_extract_bit(res, bitsize - 1);

  Inst *zero = bb->value_inst(0, bitsize);
  Inst *n = rm;
  Inst *z;
  if (is_negx)
    {
      Inst *eq = bb->build_inst(Op::EQ, res, zero);
      z = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::z]);
      z = bb->build_inst(Op::AND, z, eq);
    }
  else
    z = bb->build_inst(Op::EQ, arg, zero);
  Inst *v = bb->build_inst(Op::AND, dm, rm);
  Inst *c = bb->build_inst(Op::OR, dm, rm);
  Inst *x = c;
  set_xnzvc(x, n, z, v, c);

  if (is_kind(1, Lexeme::dreg))
    write_dreg(get_dreg(1), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_not(uint32_t bitsize)
{
  Inst *arg;
  Inst *ptr = nullptr;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg = get_dreg_value(idx++, bitsize);
  else
    {
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  Inst *res = bb->build_inst(Op::NOT, arg);

  set_nz00(res);

  if (is_kind(1, Lexeme::dreg))
    write_dreg(get_dreg(1), res);
  else
    bb->build_inst(Op::STORE_BE, ptr, res);
}

void Parser::process_scc(Cond_code cc)
{
  Inst *res = bb->build_inst(Op::SEXT, build_cond(cc), 8);

  if (is_kind(1, Lexeme::dreg))
    {
      Inst *dest = get_dreg(1);
      get_end_of_line(2);

      write_dreg(dest, res);
    }
  else
    {
      auto [ptr, idx] = get_addr(1, 8);
      bb->build_inst(Op::STORE_BE, ptr, res);
      get_end_of_line(idx);
    }
}

void Parser::process_tst(uint32_t bitsize)
{
  Inst *arg;
  unsigned idx = 1;
  if (is_kind(idx, Lexeme::dreg))
    arg = get_dreg_value(idx++, bitsize);
  else if (is_kind(idx, Lexeme::areg))
    arg = get_areg_value(idx++, bitsize);
  else
    {
      Inst *ptr;
      std::tie(ptr, idx) = get_addr(idx, bitsize);
      arg = bb->build_inst(Op::LOAD_BE, ptr, bitsize / 8);
    }
  get_end_of_line(idx);

  set_nz00(arg);
}

void Parser::process_call()
{
  std::string_view name = get_name(1);
  get_end_of_line(2);

  if (name == "abort" || name == "__assert_fail" || name == "__assert_func")
    {
      Inst *b1 = bb->value_inst(1, 1);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::abort], b1);
      bb->build_br_inst(rstate->abort_bb);
      bb = func->build_bb();
      return;
    }
  if (name == "__addvsi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      bb->build_inst(Op::UB, bb->build_inst(Op::SADD_OVERFLOW, arg1, arg2));
      Inst *res = bb->build_inst(Op::ADD, arg1, arg2);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__ashldi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      Inst *bitsize = bb->value_inst(64, 32);
      bb->build_inst(Op::UB, bb->build_inst(Op::ULE, bitsize, arg2));
      arg2 = bb->build_inst(Op::ZEXT, bb->build_trunc (arg2, 6), 64);
      Inst *res = bb->build_inst(Op::SHL, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "__ashrdi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      Inst *bitsize = bb->value_inst(64, 32);
      bb->build_inst(Op::UB, bb->build_inst(Op::ULE, bitsize, arg2));
      arg2 = bb->build_inst(Op::ZEXT, bb->build_trunc (arg2, 6), 64);
      Inst *res = bb->build_inst(Op::ASHR, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "__clrsbdi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *res = bb->build_trunc(gen_clrsb(bb, arg), 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__clrsbsi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *res = gen_clrsb(bb, arg);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__ctzdi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *zero = bb->value_inst(0, arg->bitsize);
      Inst *ub = bb->build_inst(Op::EQ, arg, zero);
      bb->build_inst(Op::UB, ub);
      Inst *res = bb->build_trunc(gen_ctz(bb, arg), 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__divdi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *eight = bb->value_inst(8, 32);
      Inst *ptr = bb->build_inst(Op::ADD, sp, eight);
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 8);
      Inst *zero = bb->value_inst(0, 64);
      bb->build_inst(Op::UB, bb->build_inst(Op::EQ, arg2, zero));
      Inst *res = bb->build_inst(Op::SDIV, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "exit")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *exit_val = bb->build_inst(Op::LOAD_BE, sp, 4);

      Inst *b1 = bb->value_inst(1, 1);
      exit_val = bb->build_trunc(exit_val, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::exit], b1);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::exit_val],
		     exit_val);
      bb->build_br_inst(rstate->abort_bb);
      bb = func->build_bb();
      return;
    }
  if (name == "__ffsdi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *res = gen_ffs(arg);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__lshrdi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      Inst *bitsize = bb->value_inst(64, 32);
      bb->build_inst(Op::UB, bb->build_inst(Op::ULE, bitsize, arg2));
      arg2 = bb->build_inst(Op::ZEXT, bb->build_trunc (arg2, 6), 64);
      Inst *res = bb->build_inst(Op::LSHR, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "memcpy" || name == "memmove")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *dest_ptr = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *src_ptr =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32)), 4);
      Inst *size =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32)), 4);
      bb->build_inst(Op::MEMMOVE, dest_ptr, src_ptr, size);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], dest_ptr);
      return;
    }
  if (name == "mempcpy")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *dest_ptr = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *src_ptr =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32)), 4);
      Inst *size =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32)), 4);
      bb->build_inst(Op::MEMMOVE, dest_ptr, src_ptr, size);
      Inst *res = bb->build_inst(Op::ADD, dest_ptr, size);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "memset")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *dest_ptr = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *value =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32)), 4);
      Inst *size =
	bb->build_inst(Op::LOAD_BE,
		       bb->build_inst(Op::ADD, sp, bb->value_inst(8, 32)), 4);
      value = bb->build_trunc(value, 8);
      bb->build_inst(Op::MEMSET, dest_ptr, value, size);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], dest_ptr);
      return;
    }
  if (name == "__moddi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *eight = bb->value_inst(8, 32);
      Inst *ptr = bb->build_inst(Op::ADD, sp, eight);
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 8);
      Inst *zero = bb->value_inst(0, 64);
      bb->build_inst(Op::UB, bb->build_inst(Op::EQ, arg2, zero));
      Inst *res = bb->build_inst(Op::SREM, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "__mulvsi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      bb->build_inst(Op::UB, bb->build_inst(Op::SMUL_OVERFLOW, arg1, arg2));
      Inst *res = bb->build_inst(Op::MUL, arg1, arg2);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__negvsi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *min_int_inst = bb->value_inst(0x80000000, 32);
      bb->build_inst(Op::UB, bb->build_inst(Op::EQ, arg, min_int_inst));
      Inst *res = bb->build_inst(Op::NEG, arg);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__paritydi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *res = bb->build_trunc(gen_parity(bb, arg), 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__paritysi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *res = gen_parity(bb, arg);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__popcountdi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *res = bb->build_trunc(gen_popcount(bb, arg), 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__popcountsi2")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *res = gen_popcount(bb, arg);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__subvsi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 4);
      Inst *ptr = bb->build_inst(Op::ADD, sp, bb->value_inst(4, 32));
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 4);
      bb->build_inst(Op::UB, bb->build_inst(Op::SSUB_OVERFLOW, arg1, arg2));
      Inst *res = bb->build_inst(Op::SUB, arg1, arg2);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res);
      return;
    }
  if (name == "__udivdi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *eight = bb->value_inst(8, 32);
      Inst *ptr = bb->build_inst(Op::ADD, sp, eight);
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 8);
      Inst *zero = bb->value_inst(0, 64);
      bb->build_inst(Op::UB, bb->build_inst(Op::EQ, arg2, zero));
      Inst *res = bb->build_inst(Op::UDIV, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }
  if (name == "__umoddi3")
    {
      Inst *sp = bb->build_inst(Op::READ, rstate->registers[M68kRegIdx::a7]);
      Inst *arg1 = bb->build_inst(Op::LOAD_BE, sp, 8);
      Inst *eight = bb->value_inst(8, 32);
      Inst *ptr = bb->build_inst(Op::ADD, sp, eight);
      Inst *arg2 = bb->build_inst(Op::LOAD_BE, ptr, 8);
      Inst *zero = bb->value_inst(0, 64);
      bb->build_inst(Op::UB, bb->build_inst(Op::EQ, arg2, zero));
      Inst *res = bb->build_inst(Op::UREM, arg1, arg2);
      Inst *res_d0 = bb->build_inst(Op::EXTRACT, res, 63, 32);
      Inst *res_d1 = bb->build_trunc(res, 32);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d0], res_d0);
      bb->build_inst(Op::WRITE, rstate->registers[M68kRegIdx::d1], res_d1);
      return;
    }

  throw Not_implemented("call " + std::string(name));
}

void Parser::parse_function()
{
  if (tokens[0].kind == Lexeme::label_def)
  {
    Basic_block *dest_bb = get_bb_def(0);
    get_end_of_line(1);

    if (bb)
      bb->build_br_inst(dest_bb);
    bb = dest_bb;
    return;
  }

  if (tokens[0].kind != Lexeme::name)
    throw Parse_error("syntax error: " + std::string(token_string(tokens[0])),
		      line_number);

  std::string_view name = get_name(0);
  if (name.starts_with(".cfi"))
    ;
  else if (name.starts_with(".LF"))
    ;
  else if (name.starts_with(".align"))
    ;
  else if (name.starts_with(".long")
	   || name.starts_with(".short"))
    ;
  else if (name == ".section")
    {
      if (tokens.size() > 1)
	{
	  if (get_name(1) == "__patchable_function_entries")
	    throw Not_implemented("attribute patchable_function_entry");
	}
      throw Parse_error(".section in the middle of a function", line_number);
    }
  else if (name == "add.l" || name == "addq.l")
    process_add(32);
  else if (name == "add.w" || name == "addq.w")
    process_add(16);
  else if (name == "add.b" || name == "addq.b")
    process_add(8);
  else if (name == "addx.l")
    process_add(32, true);
  else if (name == "addx.w")
    process_add(16, true);
  else if (name == "addx.b")
    process_add(8, true);
  else if (name == "and.l")
    process_binary_bitwise(Op::AND, 32);
  else if (name == "and.w")
    process_binary_bitwise(Op::AND, 16);
  else if (name == "and.b")
    process_binary_bitwise(Op::AND, 8);
  else if (name == "asr.l")
    process_shift(Op::ASHR, 32);
  else if (name == "asr.w")
    process_shift(Op::ASHR, 16);
  else if (name == "asr.b")
    process_shift(Op::ASHR, 8);
  else if (name == "bchg")
    process_bchg();
  else if (name == "bclr")
    process_bclr();
  else if (name == "bfexts")
    process_bfext(Op::SEXT);
  else if (name == "bfextu")
    process_bfext(Op::ZEXT);
  else if (name == "bfffo")
    process_bfffo();
  else if (name == "bftst")
    process_bftst();
  else if (name == "bset")
    process_bset();
  else if (name == "btst")
    process_btst();
  else if (name == "clr.l")
    process_clr(32);
  else if (name == "clr.w")
    process_clr(16);
  else if (name == "clr.b")
    process_clr(8);
  else if (name == "cmp.l" || name == "cmpm.l")
    process_cmp(32);
  else if (name == "cmp.w" || name == "cmpm.w")
    process_cmp(16);
  else if (name == "cmp.b" || name == "cmpm.b")
    process_cmp(8);
  else if (name == "dbra")
    process_dbra();
  else if (name == "eor.l")
    process_binary_bitwise(Op::XOR, 32);
  else if (name == "eor.w")
    process_binary_bitwise(Op::XOR, 16);
  else if (name == "eor.b")
    process_binary_bitwise(Op::XOR, 8);
  else if (name == "exg")
    process_exg();
  else if (name == "ext.l")
    process_ext(16, 32);
  else if (name == "ext.w")
    process_ext(8, 16);
  else if (name == "extb.l")
    process_ext(8, 32);
  else if (name == "fadd.s")
    process_fbinary(Op::FADD, 32);
  else if (name == "fadd.d")
    process_fbinary(Op::FADD, 64);
  else if (name == "fdiv.s")
    process_fbinary(Op::FDIV, 32);
  else if (name == "fdiv.d")
    process_fbinary(Op::FDIV, 64);
  else if (name == "fmove.s")
    process_fmove(32);
  else if (name == "fmove.d")
    process_fmove(64);
  else if (name == "fmul.s")
    process_fbinary(Op::FMUL, 32);
  else if (name == "fmul.d")
    process_fbinary(Op::FMUL, 64);
  else if (name == "fsub.s")
    process_fbinary(Op::FSUB, 32);
  else if (name == "fsub.d")
    process_fbinary(Op::FSUB, 64);
  else if (name == "jcc")
    process_jcc(Cond_code::CC);
  else if (name == "jcs")
    process_jcc(Cond_code::CS);
  else if (name == "jeq")
    process_jcc(Cond_code::EQ);
  else if (name == "jge")
    process_jcc(Cond_code::GE);
  else if (name == "jgt")
    process_jcc(Cond_code::GT);
  else if (name == "jhi")
    process_jcc(Cond_code::HI);
  else if (name == "jle")
    process_jcc(Cond_code::LE);
  else if (name == "jls")
    process_jcc(Cond_code::LS);
  else if (name == "jlt")
    process_jcc(Cond_code::LT);
  else if (name == "jmi")
    process_jcc(Cond_code::MI);
  else if (name == "jne")
    process_jcc(Cond_code::NE);
  else if (name == "jpl")
    process_jcc(Cond_code::PL);
  else if (name == "jvc")
    process_jcc(Cond_code::VC);
  else if (name == "jvs")
    process_jcc(Cond_code::VS);
  else if (name == "jra")
    process_jra();
  else if (name == "jsr")
    process_call();
  else if (name == "lea")
    process_lea();
  else if (name == "link.l" || name == "link.w")
    process_link();
  else if (name == "lsl.l")
    process_shift(Op::SHL, 32);
  else if (name == "lsl.w")
    process_shift(Op::SHL, 16);
  else if (name == "lsl.b")
    process_shift(Op::SHL, 8);
  else if (name == "lsr.l")
    process_shift(Op::LSHR, 32);
  else if (name == "lsr.w")
    process_shift(Op::LSHR, 16);
  else if (name == "lsr.b")
    process_shift(Op::LSHR, 8);
  else if (name == "move.l" || name == "mov.l")
    process_move(32);
  else if (name == "move.w" || name == "mov.w")
    process_move(16);
  else if (name == "move.b" || name == "mov.b")
    process_move(8);
  else if (name == "movem.l")
    process_movem(32);
  else if (name == "movem.w")
    process_movem(16);
  else if (name == "moveq")
    process_moveq();
  else if (name == "muls.l")
    process_mul(32, true);
  else if (name == "muls.w")
    process_mul(16, true);
  else if (name == "mulu.l")
    process_mul(32);
  else if (name == "mulu.w")
    process_mul(16);
  else if (name == "neg.l")
    process_neg(32);
  else if (name == "neg.w")
    process_neg(16);
  else if (name == "neg.b")
    process_neg(8);
  else if (name == "negx.l")
    process_neg(32, true);
  else if (name == "negx.w")
    process_neg(16, true);
  else if (name == "negx.b")
    process_neg(8, true);
  else if (name == "nop")
    process_nop();
  else if (name == "not.l")
    process_not(32);
  else if (name == "not.w")
    process_not(16);
  else if (name == "not.b")
    process_not(8);
  else if (name == "or.l")
    process_binary_bitwise(Op::OR, 32);
  else if (name == "or.w")
    process_binary_bitwise(Op::OR, 16);
  else if (name == "or.b")
    process_binary_bitwise(Op::OR, 8);
  else if (name == "pea")
    process_pea();
  else if (name == "rts")
    process_rts();
  else if (name == "rol.l")
    process_rol(32);
  else if (name == "rol.w")
    process_rol(16);
  else if (name == "rol.b")
    process_rol(8);
  else if (name == "ror.l")
    process_ror(32);
  else if (name == "ror.w")
    process_ror(16);
  else if (name == "ror.b")
    process_ror(8);
  else if (name == "scc")
    process_scc(Cond_code::CC);
  else if (name == "scs")
    process_scc(Cond_code::CS);
  else if (name == "seq")
    process_scc(Cond_code::EQ);
  else if (name == "sge")
    process_scc(Cond_code::GE);
  else if (name == "sgt")
    process_scc(Cond_code::GT);
  else if (name == "shi")
    process_scc(Cond_code::HI);
  else if (name == "sle")
    process_scc(Cond_code::LE);
  else if (name == "sls")
    process_scc(Cond_code::LS);
  else if (name == "slt")
    process_scc(Cond_code::LT);
  else if (name == "smi")
    process_scc(Cond_code::MI);
  else if (name == "sne")
    process_scc(Cond_code::NE);
  else if (name == "spl")
    process_scc(Cond_code::PL);
  else if (name == "svc")
    process_scc(Cond_code::VC);
  else if (name == "svs")
    process_scc(Cond_code::VS);
  else if (name == "sf")
    process_scc(Cond_code::F);
  else if (name == "st")
    process_scc(Cond_code::T);
  else if (name == "sub.l" || name == "subq.l")
    process_sub(32);
  else if (name == "sub.w" || name == "subq.w")
    process_sub(16);
  else if (name == "sub.b" || name == "subq.b")
    process_sub(8);
  else if (name == "subx.l")
    process_sub(32, true);
  else if (name == "subx.w")
    process_sub(16, true);
  else if (name == "subx.b")
    process_sub(8, true);
  else if (name == "swap")
    process_swap();
  else if (name == "trap")
    process_trap();
  else if (name == "tst.l")
    process_tst(32);
  else if (name == "tst.w")
    process_tst(16);
  else if (name == "tst.b")
    process_tst(8);
  else if (name == "unlk")
    process_unlk();
  else
    throw Parse_error("unhandled instruction: "s + std::string(name),
		      line_number);
}

void Parser::lex_line()
{
  tokens.clear();
  while (buf[pos] != '\n' && buf[pos] != ';')
    {
      skip_space_and_comments();
      if (buf[pos] == '\n')
	break;
      if (buf[pos] == '-'
	  && !tokens.empty()
	  && tokens.back().kind != Lexeme::hash)
        {
	  tokens.emplace_back(Lexeme::minus, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '+')
        {
	  tokens.emplace_back(Lexeme::plus, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '*')
        {
	  tokens.emplace_back(Lexeme::asterisk, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '0' && buf[pos + 1] == 'x')
	lex_hex();
      else if (isdigit(buf[pos])
	       || (buf[pos] == '-' && isdigit(buf[pos + 1])))
	lex_integer();
      else if (buf[pos] == '%')
        lex_reg();
      else if (buf[pos] == '#')
	{
	  tokens.emplace_back(Lexeme::hash, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '"')
	lex_string();
      else if (buf[pos] == '.'
	       && buf[pos + 1] == 'L'
	       && isdigit(buf[pos + 2]))
	lex_label_or_label_def();
      else if (isalpha(buf[pos]) || buf[pos] == '_' || buf[pos] == '.')
	lex_name();
      else if (buf[pos] == ',')
	{
	  tokens.emplace_back(Lexeme::comma, pos, 1);
	  pos++;
	}
      else if (buf[pos] == ':')
	{
	  tokens.emplace_back(Lexeme::colon, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '@')
	{
	  tokens.emplace_back(Lexeme::at, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '(')
	{
	  tokens.emplace_back(Lexeme::left_paren, pos, 1);
	  pos++;
	}
      else if (buf[pos] == ')')
	{
	  tokens.emplace_back(Lexeme::right_paren, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '{')
	{
	  tokens.emplace_back(Lexeme::left_brace, pos, 1);
	  pos++;
	}
      else if (buf[pos] == '}')
	{
	  tokens.emplace_back(Lexeme::right_brace, pos, 1);
	  pos++;
	}
      else
	throw Parse_error("syntax error", line_number);
    }
  pos++;
}

void Parser::parse_function_data()
{
  size_t orig_pos = pos;

  std::vector<Inst *> data;
  for (;;)
    {
      if (pos == buf.size() - 1)
	break;

      if (buf[pos] == '.')
	{
	  std::optional<std::string_view> label = parse_label_def();
	  if (label)
	    {
	      size_t offset = data.size();
	      std::vector<Builtin> builtins;
	      if (parse_data(rstate->entry_bb, data, builtins))
		{
		  if (builtins.size() != 0)
		    throw Parse_error("builtin symbol as data", line_number);
		  label_name2offset.emplace(*label, offset);
		}
	    }
	}
      else if (buf[pos] == '_' || isalpha(buf[pos]))
	{
	  // This is a global label, so we are done with the function.
	  break;
	}
      else
	skip_line();
    }
  pos = orig_pos;

  Basic_block *entry_bb = rstate->entry_bb;
  Inst *id = rstate->next_local_mem_id();
  Inst *mem_size = entry_bb->value_inst(data.size(), module->ptr_offset_bits);
  Inst *flags = entry_bb->value_inst(MEM_CONST, 32);
  Inst *mem = entry_bb->build_inst(Op::MEMORY, id, mem_size, flags);
  for (size_t i = 0; i < data.size(); i++)
    {
      Inst *off = entry_bb->value_inst(i, mem->bitsize);
      Inst *ptr = entry_bb->build_inst(Op::ADD, mem, off);
      entry_bb->build_inst(Op::STORE, ptr, data[i]);
    }
  function_data_mem = mem;
}

Function *Parser::parse(std::string const& file_name)
{
  enum class state {
    global,
    function,
    basic_block,
    instruction,
    done
  };

  std::ifstream file(file_name);
  if (!file)
    throw Parse_error("Could not open file.", 0);
  file.seekg(0, std::ios::end);
  size_t file_size = file.tellg();
  file.seekg(0, std::ios::beg);
  buf.resize(file_size + 1);
  if (!file.read(buf.data(), file_size))
    throw Parse_error("Could not read file.", 0);
  buf[file_size] = '\n';

  // The parsing code has problems with Unicode characters in labels.
  // Report "not implemented" for all uses of non-ASCII characters for
  // now.
  for (auto c : buf)
    {
      if ((unsigned char)c > 127)
	throw Not_implemented("non-ASCII character in assembly file");
    }

  module = rstate->module;
  assert(module->functions.size() == 2);
  src_func = module->functions[0];

  parse_rodata(rstate->entry_bb);

  state parser_state = state::global;
  pos = 0;
  while (parser_state != state::done) {
    if (pos == file_size)
      break;
    assert(pos < file_size);

    if (pos == 0 || buf[pos] != ';')
      line_number++;

    if (parser_state == state::global)
      {
	std::optional<std::string_view> label = parse_label_def();
	if (!label)
	  continue;

	if (label == rstate->func_name)
	  {
	    func = module->functions[1];
	    Basic_block *entry_bb = rstate->entry_bb;

	    bb = func->build_bb();
	    entry_bb->build_br_inst(bb);

	    for (const auto& [name, mem] : rstate->sym_name2mem)
	      {
		if (!sym_name2data.contains(name))
		  continue;
		std::vector<Inst *>& data = sym_name2data.at(name);
		for (size_t i = 0; i < data.size(); i++)
		  {
		    Inst *off = entry_bb->value_inst(i, mem->bitsize);
		    Inst *ptr = entry_bb->build_inst(Op::ADD, mem, off);
		    entry_bb->build_inst(Op::STORE, ptr, data[i]);
		  }
	      }

	    parse_function_data();

	    parser_state = state::function;
	  }
	continue;
      }

    lex_line();
    if (tokens.empty())
      continue;

    if (parser_state == state::function)
      {
	if (tokens[0].kind == Lexeme::name && get_name(0) == ".size")
	  {
	    // We may have extra labels after the function, such as:
	    //
	    //   foo:
	    //        ret
	    //   .L4:
	    //        .size   foo, .-foo
	    //
	    // Make this valid by branching back to bb (this is then
	    // removed when building RPO as the BB is unreachable).
	    if (bb)
	      {
		bb->build_br_inst(bb);
		bb = nullptr;
	      }

	    parser_state = state::done;
	    continue;
	  }
	parse_function();
      }
    else
      {
	throw Parse_error("Cannot happen", line_number);
      }
  }

  if (parser_state != state::done)
    throw Parse_error("EOF in the middle of a function", line_number);

  return func;
}

} // end anonymous namespace

Inst *m68k_state::next_local_mem_id()
{
  if (id_local > max_id_local)
    throw Not_implemented("too many local variables");
  return entry_bb->value_inst(id_local++, module->ptr_id_bits);
}

Function *parse_m68k(std::string const& file_name, m68k_state *state)
{
  Parser p(state);
  Function *func = p.parse(file_name);
  reverse_post_order(func);
  return func;
}

} // end namespace smtgcc

"""trace_graph: run real code once and draw it as a graph of source lines and tensors.

Why: reading unfamiliar model code means tracking which tensor goes where, in which shape.
A hand-drawn graph can be wrong; this one is recorded from an actual run.

What it records (only for the files you name, the "watched" files):
  - every Python function call in a watched file  -> a FRAME (a block in the graph)
  - every executed line in a watched frame         -> a LINE EXECUTION
  - every torch op, attributed to the innermost watched line that was running -> an OP
    (ops inside unwatched code, e.g. a HuggingFace ViT or nn.Linear, count for the watched
    line that called it)
  - every tensor by identity (shape, whether it is a view, the variable names it was bound to)

What it draws (a VIEW you choose: which functions are opened as blocks):
  - function node  = one source line (file:line + the code), "x N" if it ran N times
  - tensor node    = a tensor passed from one line to another (names, shape, view/copy)
  - block          = an opened function (a dashed box), nested; "x N" if it was called N times
  - a function you do not open is folded into the line that called it.
  Lines with no tensor op (asserts, dict bookkeeping) make no node; dict aliases show as
  extra names on the tensor.

Use:
    tr = Trace(files=[path_a, path_b])
    with tr:
        out = model.get_cost(info, candidates)
    g = tr.graph(root="JEPA.get_cost", open={"JEPA.rollout", "JEPA.predict"})
    print(g.text())              # the same graph as text, for checking
    g.render("out/graph")        # out/graph.dot and out/graph.svg (needs Graphviz `dot`)

Limits: one thread; backward() is C++ and not traced; a line split over several physical
lines is attributed to the line Python reports as running.
"""
import html
import linecache
import os
import subprocess
import sys
from collections import defaultdict

import torch
from torch.overrides import TorchFunctionMode


def _tensors(x, out):
    """Collect tensors from nested args (tuples, lists, dicts)."""
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _tensors(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _tensors(v, out)
    return out


def _qualname(frame):
    """'Class.method' for methods (from `self`), else the function name (Python 3.10 has no co_qualname)."""
    self = frame.f_locals.get("self")
    name = frame.f_code.co_name
    return f"{type(self).__name__}.{name}" if self is not None else name


class _Mode(TorchFunctionMode):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))                 # the mode is switched off inside this call
        self.trace._op(func, args, kwargs or {}, out)
        return out


class Trace:
    def __init__(self, files):
        self.files = {os.path.abspath(f) for f in files}
        self.frames = {}         # frame id -> dict(qual, file, def_line, parent_le)
        self.les = {}            # line-execution id -> dict(frame, line)
        self.ops = []            # dict(le, name, ins=[tid], outs=[tid])
        self.tensors = {}        # tid -> dict(shape, param, names={(frame, name)})
        self._tid = {}           # id(tensor) -> tid (tensors are kept alive in _keep, so ids stay unique)
        self._keep = []
        self._stack = []         # watched frames now running: [frame object, frame id, current le id]

    # ---- recording -------------------------------------------------------------------------
    def _watched(self, code):
        return os.path.abspath(code.co_filename) in self.files and not code.co_name.startswith("<")

    def _global(self, frame, event, arg):
        if event != "call" or not self._watched(frame.f_code):
            return None
        fid = len(self.frames)
        parent_le = self._stack[-1][2] if self._stack else None
        self.frames[fid] = dict(qual=_qualname(frame), file=os.path.abspath(frame.f_code.co_filename),
                                def_line=frame.f_code.co_firstlineno, parent_le=parent_le)
        self._stack.append([frame, fid, None])
        return self._local

    def _local(self, frame, event, arg):
        top = self._stack[-1] if self._stack else None
        if top is None or top[0] is not frame:
            return self._local
        if event == "line":
            self._names(frame, top[1])
            le = len(self.les)
            self.les[le] = dict(frame=top[1], line=frame.f_lineno)
            top[2] = le
        elif event == "return":
            self._names(frame, top[1])
            if isinstance(arg, torch.Tensor) and id(arg) in self._tid:
                self.tensors[self._tid[id(arg)]]["names"].add((top[1], "return"))
            self._stack.pop()
        return self._local

    def _names(self, frame, fid):
        """Record which local variables (and dict entries) currently hold which tracked tensor."""
        for k, v in frame.f_locals.items():
            if k == "self":
                continue
            if isinstance(v, torch.Tensor) and id(v) in self._tid:
                self.tensors[self._tid[id(v)]]["names"].add((fid, k))
            elif isinstance(v, dict):
                for dk, dv in v.items():
                    if isinstance(dv, torch.Tensor) and id(dv) in self._tid:
                        self.tensors[self._tid[id(dv)]]["names"].add((fid, f'{k}["{dk}"]'))

    def _reg(self, t, base=None):
        if id(t) not in self._tid:
            tid = len(self.tensors)
            self._tid[id(t)] = tid
            self._keep.append(t)
            self.tensors[tid] = dict(shape=tuple(t.shape), param=isinstance(t, torch.nn.Parameter),
                                     view=False, names=set())
        return self._tid[id(t)]

    def _op(self, func, args, kwargs, out):
        if not self._stack or self._stack[-1][2] is None:
            return
        outs = _tensors(out, [])
        if not outs:
            return                                           # .shape, .size(), is_tensor ...: no tensor out
        ins = _tensors(args, []) + _tensors(kwargs, [])
        in_ids = {id(t) for t in ins}
        outs = [t for t in outs if id(t) not in in_ids]       # in-place / no-op calls return an input
        if not outs:
            return
        in_ptrs = set()
        for t in ins:
            try:
                in_ptrs.add(t.untyped_storage().data_ptr())
            except Exception:
                pass
        in_t = [self._reg(t) for t in ins]
        out_t = []
        for t in outs:
            tid = self._reg(t)
            try:
                self.tensors[tid]["view"] = t.untyped_storage().data_ptr() in in_ptrs
            except Exception:
                pass
            out_t.append(tid)
        name = getattr(func, "__name__", str(func))
        self.ops.append(dict(le=self._stack[-1][2], name=name, ins=in_t, outs=out_t))

    def __enter__(self):
        self._old = sys.gettrace()
        sys.settrace(self._global)
        self._mode = _Mode(self)
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        self._mode.__exit__(*exc)
        sys.settrace(self._old)

    # ---- building a view -------------------------------------------------------------------
    def _chain(self, le):
        """[(frame id, le id), ...] from the outermost watched frame down to this line execution."""
        out = []
        while le is not None:
            fid = self.les[le]["frame"]
            out.append((fid, le))
            le = self.frames[fid]["parent_le"]
        return out[::-1]

    def graph(self, root, open=()):
        """root: qualname of the function to draw. open: qualnames drawn as blocks (root always is)."""
        open = set(open) | {root}
        g = Graph(self)
        producer = {}                                         # tid -> node key
        node_runs = defaultdict(set)                          # node key -> line executions
        block_runs = defaultdict(set)                         # block key -> frame ids
        consumed = defaultdict(set)                           # tid -> node keys reading it
        first = {}                                            # node key -> first op index (run order)
        for i, op in enumerate(self.ops):
            chain = self._chain(op["le"])
            names = [self.frames[f]["qual"] for f, _ in chain]
            if root not in names:
                continue
            chain = chain[names.index(root):]
            key, depth = (), 0
            block_runs[()].add(chain[0][0])
            # descend while the function called from this line is opened
            while True:
                fid, le = chain[depth]
                key = key + ((self.frames[fid]["qual"], self.les[le]["line"]),)
                nxt = chain[depth + 1][0] if depth + 1 < len(chain) else None
                if nxt is not None and self.frames[nxt]["qual"] in open:
                    block_runs[key].add(nxt)
                    depth += 1
                    continue
                callee = self.frames[nxt]["qual"] if nxt is not None else None
                break
            node_runs[key].add(le)
            first.setdefault(key, i)
            g.node_info[key] = dict(frame=fid, line=self.les[le]["line"], callee=callee)
            for t in op["ins"]:
                if not self.tensors[t]["param"]:
                    consumed[t].add(key)
            for t in op["outs"]:
                producer.setdefault(t, key)
        g.order = sorted(first, key=first.get)
        visible = {fid for fid, f in self.frames.items() if f["qual"] in open}
        g.build(producer, consumed, node_runs, block_runs, root, visible)
        return g


class Graph:
    def __init__(self, trace):
        self.tr = trace
        self.node_info = {}

    def build(self, producer, consumed, node_runs, block_runs, root, visible):
        tr = self.tr
        self.root = root
        self.runs = {k: len(v) for k, v in node_runs.items()}
        self.block_count = {k: len(v) for k, v in block_runs.items()}
        # tensor nodes: tensors read by a different node than the one that made them, or never read
        # but bound to a name (final results). Repeated runs of a node fold into one tensor node.
        self.tnodes = {}                                     # tensor-node key -> dict(shapes, names, view)
        self.edges = set()
        out_index = defaultdict(dict)                        # producer node -> {first name or tid: index}
        for t, info in tr.tensors.items():
            if info["param"]:
                continue
            p = producer.get(t)
            readers = consumed.get(t, set()) - ({p} if p else set())
            names = sorted({n for f, n in info["names"] if f in visible and n != "return"})
            final = p is not None and not consumed.get(t) and names
            if not readers and not final:
                continue
            if p is None and not names:
                continue                                      # unnamed outside tensor: a buffer, a constant
            label_names = names or [f"t{t}"]
            if p is None:
                tkey = ("input", label_names[0])
            else:
                slot = out_index[p].setdefault(label_names[0], len(out_index[p]))
                tkey = ("out", p, slot)
            tn = self.tnodes.setdefault(tkey, dict(shapes=[], names=set(), view=False, producer=p))
            tn["shapes"].append(info["shape"])
            tn["names"].update(label_names)
            tn["view"] = tn["view"] or info["view"]
            if p is not None:
                self.edges.add((p, tkey))
            for r in readers:
                self.edges.add((tkey, r))

    # ---- output ----------------------------------------------------------------------------
    def _src(self, key):
        info = self.node_info[key]
        f = self.tr.frames[info["frame"]]["file"]
        return f, info["line"], linecache.getline(f, info["line"]).strip()

    @staticmethod
    def _shape(shapes):
        uniq = list(dict.fromkeys(shapes))
        s = lambda x: "(" + ", ".join(map(str, x)) + ")"
        return s(uniq[0]) if len(uniq) == 1 else f"{s(uniq[0])} ... {s(uniq[-1])}"

    def text(self):
        """The graph as plain text: each line node with its inputs and outputs."""
        rows = []
        ins = defaultdict(list)
        outs = defaultdict(list)
        for a, b in self.edges:
            if a in self.tnodes:
                ins[b].append(a)
            else:
                outs[a].append(b)
        tdesc = lambda k: f"{'/'.join(sorted(self.tnodes[k]['names']))} {self._shape(self.tnodes[k]['shapes'])}" \
                          + (" [view]" if self.tnodes[k]["view"] else "")
        for key in self.order:
            f, line, code = self._src(key)
            path = " > ".join(q for q, _ in key)
            runs = self.runs[key]
            callee = self.node_info[key]["callee"]
            rows.append(f"[{path}] {os.path.basename(f)}:{line}{f'  x{runs}' if runs > 1 else ''}"
                        f"{f'  (calls {callee})' if callee else ''}\n    {code}")
            for k in ins[key]:
                rows.append(f"    in : {tdesc(k)}")
            for k in outs[key]:
                rows.append(f"    out: {tdesc(k)}")
        return "\n".join(rows)

    def dot(self):
        E = html.escape
        lines = ["digraph G {", "  rankdir=TB; nodesep=0.25; ranksep=0.3; compound=true;",
                 '  node [fontname="Helvetica", fontsize=11]; edge [color="#888780", arrowsize=0.6];']
        ids = {}
        nid = lambda k: ids.setdefault(k, f"n{len(ids)}")

        def fnode(key):
            f, line, code = self._src(key)
            runs = self.runs[key]
            callee = self.node_info[key]["callee"]
            code = code if len(code) <= 80 else code[:77] + "..."
            head = f"{os.path.basename(f)}:{line}" + (f"  ×{runs}" if runs > 1 else "")
            sub = f'<BR/><FONT POINT-SIZE="9" COLOR="#534AB7">calls {E(callee)}</FONT>' if callee else ""
            return (f'  {nid(key)} [shape=box, style="rounded,filled", fillcolor="#EEEDFE", color="#534AB7", '
                    f'URL="vscode://file/{f}:{line}", target="_blank", '
                    f'label=<<B>{E(head)}</B><BR/><FONT FACE="Menlo" POINT-SIZE="9">{E(code)}</FONT>{sub}>];')

        def tnode(k):
            tn = self.tnodes[k]
            names = sorted(tn["names"])
            nm = "<BR/>".join(E(n) for n in names[:3]) + (" ..." if len(names) > 3 else "")
            v = " view" if tn["view"] else ""
            return (f'  {nid(k)} [shape=box, style="filled", fillcolor="#E1F5EE", color="#0F6E56", '
                    f'label=<{nm}<BR/><FONT POINT-SIZE="9" COLOR="#0F6E56">{E(self._shape(tn["shapes"]))}{v}</FONT>>];')

        # nest line nodes into their blocks (block key = path of (function, calling line))
        children = defaultdict(list)
        for key in self.node_info:
            children[key[:-1]].append(key)
        tchildren = defaultdict(list)
        for k, tn in self.tnodes.items():
            tchildren[tn["producer"][:-1] if tn["producer"] else ()].append(k)
        blocks = sorted(self.block_count, key=len)
        sub_blocks = defaultdict(list)
        for b in blocks:
            if b:
                sub_blocks[b[:-1]].append(b)

        def emit_block(b, indent):
            pad = "  " * indent
            out = []
            for key in sorted(children.get(b, []), key=lambda k: k[-1][1]):
                out.append(pad + fnode(key).strip())
            for k in tchildren.get(b, []):                   # a tensor sits in its producer's block
                out.append(pad + tnode(k).strip())
            for sb in sub_blocks.get(b, []):
                qual_inner = next((self.tr.frames[self.node_info[k]["frame"]]["qual"]
                                   for k in self.node_info if k[:len(sb)] == sb and len(k) == len(sb) + 1), "?")
                n = self.block_count[sb]
                out.append(f"{pad}subgraph cluster_{nid(('block',) + sb)} {{")
                out.append(f'{pad}  label=<<B>{E(qual_inner)}</B>{"  &#215;" + str(n) if n > 1 else ""}'
                           f'<BR/><FONT POINT-SIZE="9">called from line {sb[-1][1]}</FONT>>;')
                out.append(f'{pad}  style="dashed,rounded"; color="#5F5E5A"; fontname="Helvetica"; fontsize=11;')
                out += emit_block(sb, indent + 1)
                out.append(pad + "}")
            return out

        lines.append(f"  subgraph cluster_root {{ label=<<B>{E(self.root)}</B>>; style=\"dashed,rounded\"; "
                     f'color="#5F5E5A"; fontname="Helvetica"; fontsize=12;')
        lines += emit_block((), 2)
        lines.append("  }")
        for a, b in sorted(self.edges, key=str):
            lines.append(f"  {nid(a)} -> {nid(b)};")
        lines.append("}")
        return "\n".join(lines)

    def render(self, path):
        """Write path.dot and path.svg (Graphviz). Returns the svg path."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".dot", "w") as f:
            f.write(self.dot())
        subprocess.run(["dot", "-Tsvg", path + ".dot", "-o", path + ".svg"], check=True)
        return path + ".svg"

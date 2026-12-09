"""Static check of a PyTorch checkpoint: list every class/function the pickle would import. Nothing is loaded or run."""
import pickletools, sys, zipfile
for path in sys.argv[1:]:
    z = zipfile.ZipFile(path)
    pk = [n for n in z.namelist() if n.endswith("data.pkl")]
    names, strs = set(), []
    for n in pk:
        data = z.read(n)
        for op, arg, pos in pickletools.genops(data):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strs.append(arg)
            if op.name == "GLOBAL":
                names.add(arg.replace(" ", "."))
            if op.name == "STACK_GLOBAL" and len(strs) >= 2:
                names.add(f"{strs[-2]}.{strs[-1]}")
    mods = sorted({x.split(".")[0] for x in names})
    risky = sorted(x for x in names if x.split(".")[0] in ("os", "subprocess", "builtins", "posix", "nt", "sys", "socket", "shutil", "importlib", "runpy", "pty", "webbrowser", "requests", "urllib") and x not in ("builtins.set", "builtins.getattr", "builtins.dict", "builtins.list", "builtins.tuple", "builtins.slice", "builtins.frozenset"))
    print(f"== {path}\n   top-level modules: {mods}\n   suspicious imports: {risky or 'none'}\n   {len(names)} distinct imports")

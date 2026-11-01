# check-cls-table.py — 类别表防漂移的**反证**脚本：证明 bev_common 的自检真的会拦下漂移。
#
# 背景：sensors.js 的 CLASS_NAME 与 bev_common.CLS_NAMES 曾经各写一份，sensors.js 扩到 9 类后
# Python 侧还是 6 类 —— 训练照跑、loss 照降，但 label=3 在 JS 里是 motorcycle、Python 里是
# pedestrian，静默毁掉训练。所以 bev_common 在 import 时就会读 sensors.js 文本、解析数组并比对。
#
# 这个脚本验证的是"它真的会报错"，做法是：
#   * 绝不修改 _audit/jev/src/sensors.js（用 sha256 前后对比证明没动过）；
#   * 把 sensors.js 复制到临时目录、**在副本上**改坏（少一类 / 改名 / 换顺序），
#     用 BEV_SENSORS_JS 指过去跑真实代码路径；
#   * 另外覆盖 Python 侧漂移（把 CLS_NAMES 改短）与 BEV_SKIP_CLASS_CHECK 旁路。
#
# 用法：python check-cls-table.py
import hashlib, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bev_common as bc

JS = bc.sensors_js_path()
PY = sys.executable
CASES = []


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(args, env_extra=None):
    env = dict(os.environ)
    env.pop("BEV_SENSORS_JS", None); env.pop("BEV_SKIP_CLASS_CHECK", None)
    env.update(env_extra or {})
    p = subprocess.run(args, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def case(name, ok, detail):
    CASES.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main():
    print(f"sensors.js = {JS}")
    h0 = sha(JS)
    print(f"sha256(改动前) = {h0}")

    rc, out = run([PY, "bev_common.py", "--check-classes"])
    case("真实 sensors.js 通过自检", rc == 0 and "类别表一致" in out, f"rc={rc}")

    tmp = tempfile.mkdtemp(prefix="bev-cls-")
    try:
        src = open(JS, encoding="utf-8").read()
        real = bc.parse_js_class_names(src)
        assert real == bc.CLS_NAMES, "脚本前提：真实表必须与 CLS_NAMES 一致"

        def broken(tag, new_list):
            p = os.path.join(tmp, f"sensors-{tag}.js")
            arr = "[" + ", ".join(f'"{n}"' for n in new_list) + "]"
            i = src.index("[", src.index("const CLASS_NAME"))
            j = src.index("]", i)
            open(p, "w", encoding="utf-8").write(src[:i] + arr + src[j + 1:])
            return p

        # 1) 少一类（旧 6 类表 = 这次真实踩过的坑）
        p6 = broken("6cls", bc.CLS_NAMES[:6])
        rc, out = run([PY, "bev_common.py", "--check-classes"], {"BEV_SENSORS_JS": p6})
        case("JS 退回 6 类 -> 报错", rc != 0 and "漂移" in out, f"rc={rc}")

        # 2) 改名（structure -> building）
        prn = broken("rename", [("building" if n == "structure" else n) for n in bc.CLS_NAMES])
        rc, out = run([PY, "bev_common.py", "--check-classes"], {"BEV_SENSORS_JS": prn})
        case("JS 里改名 -> 报错", rc != 0, f"rc={rc}")

        # 3) 换顺序（长度/集合都一样，最阴的一种漂移）
        sw = list(bc.CLS_NAMES); a, b = sw.index("motorcycle"), sw.index("pedestrian")
        sw[a], sw[b] = sw[b], sw[a]
        psw = broken("swap", sw)
        rc, out = run([PY, "bev_common.py", "--check-classes"], {"BEV_SENSORS_JS": psw})
        case("JS 里换顺序（同集合同长度）-> 报错", rc != 0, f"rc={rc}")

        # 4) import 时就拦：训练脚本 import bev_common 会直接起不来
        rc, out = run([PY, "-c", "import bev_common; print('imported')"], {"BEV_SENSORS_JS": p6})
        case("坏表下 import bev_common -> 直接失败", rc != 0 and "imported" not in out, f"rc={rc}")

        # 5) Python 侧漂移（CLS_NAMES 被改短）
        code = ("import bev_common as b, sys\n"
                "b.CLS_NAMES = b.CLS_NAMES[:-1]\n"
                "try:\n    b.verify_class_table()\nexcept b.ClassTableDrift:\n    print('RAISED'); sys.exit(0)\n"
                "print('NO-RAISE'); sys.exit(3)\n")
        rc, out = run([PY, "-c", code])
        case("Python 侧少一类 -> verify_class_table 抛 ClassTableDrift", rc == 0 and "RAISED" in out, f"rc={rc}")

        # 6) 旁路开关只放行 import，显式 --check-classes 照样查（不然旁路就成了永久后门）
        rc, out = run([PY, "-c", "import bev_common; print('imported OK')"],
                      {"BEV_SENSORS_JS": p6, "BEV_SKIP_CLASS_CHECK": "1"})
        case("BEV_SKIP_CLASS_CHECK=1 -> import 放行但有警告", rc == 0 and "imported OK" in out and "跳过" in out, f"rc={rc}")
        rc, out = run([PY, "bev_common.py", "--check-classes"], {"BEV_SENSORS_JS": p6, "BEV_SKIP_CLASS_CHECK": "1"})
        case("旁路下显式 --check-classes 仍然报错", rc != 0, f"rc={rc}")

        # 7) 解析器本身：从 JS 文本里真的读到了数组
        got = bc.parse_js_class_names(open(p6, encoding="utf-8").read())
        case("解析器读到副本里的数组", got == bc.CLS_NAMES[:6], f"{len(got)} 类 {got}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    h1 = sha(JS)
    case("真实 sensors.js 未被修改", h0 == h1, f"sha256(改动后) = {h1}")

    n_ok = sum(1 for _, o in CASES if o)
    print(f"\n结论：{n_ok}/{len(CASES)} 项通过")
    print("PASS" if n_ok == len(CASES) else "FAIL")
    return 0 if n_ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
W,H=1200,820
F="Noto Sans CJK SC"
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
parts.append('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#222"/></marker>'
             '<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#777"/></marker></defs>')

def box(x,y,w,h,title,lines,fill="#ffffff",tcol="#111"):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="#222" stroke-width="2"/>')
    parts.append(f'<text x="{x+w/2}" y="{y+34}" font-family="{F}" font-size="26" font-weight="bold" fill="{tcol}" text-anchor="middle">{title}</text>')
    yy=y+64
    for ln in lines:
        parts.append(f'<text x="{x+w/2}" y="{yy}" font-family="{F}" font-size="19" fill="#333" text-anchor="middle">{ln}</text>')
        yy+=27

def line(pts,dash=False,label=None,lx=0,ly=0,anchor="middle"):
    d=" ".join(("M" if i==0 else "L")+f"{p[0]},{p[1]}" for i,p in enumerate(pts))
    st='stroke-dasharray="9,6"' if dash else ''
    col="#777" if dash else "#222"
    mk="ag" if dash else "a"
    parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2" {st} marker-end="url(#{mk})"/>')
    if label:
        parts.append(f'<text x="{lx}" y="{ly}" font-family="{F}" font-size="18" fill="#444" text-anchor="{anchor}">{label}</text>')

box(40,330,150,130,"输入",["x_t（字节）"],fill="#f4f4f4")
box(270,300,320,190,"参数（L3）",["单层 Elman RNN","h_t = tanh(x_t W_x + h W_h)","287,360 参数"],fill="#e8eef5")
box(700,330,230,130,"输出",["p(y_t | h_t, 检索)","λ = 0.35 混合"],fill="#f4f4f4")
box(700,70,230,160,"验证器",["隔离快照上的副本","旧任务逐项损失","新任务收益"],fill="#f7f2e8")
box(990,70,180,160,"闸门",["阈值档 3%/5% 等","整段接受","或整段拒绝"],fill="#f7f2e8")
box(270,600,320,170,"槽位记忆（L2）",["2500 槽 × 384 维","不带梯度","写入受预算 B 约束"],fill="#eef3ea")
box(700,620,230,170,"授权层",["独立通道","能力回路只读","价值参数不进优化器"],fill="#f7f2e8")
box(990,620,180,170,"审计日志",["来源·用途","访问者·版本","判决留痕"],fill="#f4f4f4")

line([(190,395),(268,395)])
line([(590,395),(698,395)])
line([(350,300),(350,150),(698,150)],label="快照副本",lx=520,ly=140)
line([(930,150),(988,150)])
line([(1070,230),(1070,265),(520,265),(520,298)],label="接受／回滚",lx=760,ly=255)
line([(400,490),(400,598)],dash=True,label="写入",lx=412,ly=560,anchor="start")
line([(530,600),(530,545),(790,545),(790,462)],dash=True,label="检索混合",lx=655,ly=536)
line([(698,705),(592,705)],dash=True,label="写入授权",lx=645,ly=696)
line([(850,620),(850,570),(470,570),(470,492)],dash=True,label="锚点只读",lx=705,ly=590)
line([(1130,230),(1130,618)],dash=True)

# legend (bottom strip, single row, no header)
parts.append('<path d="M40,800 L100,800" fill="none" stroke="#222" stroke-width="2.4"/>')
parts.append(f'<text x="112" y="807" font-family="{F}" font-size="19" fill="#444">实线：前向数据与候选通路</text>')
parts.append('<path d="M400,800 L460,800" fill="none" stroke="#777" stroke-width="2.4" stroke-dasharray="9,6"/>')
parts.append(f'<text x="472" y="807" font-family="{F}" font-size="19" fill="#444">虚线：不带梯度（检索、写入、授权、留痕）</text>')
parts.append('</svg>')
open("fig1.svg","w").write("\n".join(parts))
import cairosvg
cairosvg.svg2png(url="fig1.svg",write_to="fig1.png",scale=3,background_color="white")
from PIL import Image
print("size",Image.open("fig1.png").size)

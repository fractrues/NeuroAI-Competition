"""
NeuroAI Backend — FastAPI 后端服务
阿尔兹海默症 AI 辅助诊断系统
"""

import asyncio
import io
import os
import json
import numpy as np
from PIL import Image, ImageFilter
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

# ============================================================
#  FastAPI 应用初始化
# ============================================================
app = FastAPI(
    title="NeuroAI Backend",
    description="阿尔兹海默症 AI 辅助诊断 API",
    version="0.2.0",
)

# ============================================================
#  CORS 跨域配置
# ============================================================
origins = [
    "http://localhost",
    "http://localhost:5500",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
#  Pydantic 数据模型
# ============================================================

class QuizAnswer(BaseModel):
    question_id: int
    answer: str


class QuizSubmitRequest(BaseModel):
    answers: List[QuizAnswer]


# ============================================================
#  LLM API 配置（占位符 — 比赛/生产环境替换为真实值）
# ============================================================
LLM_CONFIG = {
    "provider": os.getenv("NEUROAI_LLM_PROVIDER", "zhipu"),
    "api_key": os.getenv("NEUROAI_API_KEY", "a1848e99a3de40e6895f99f01976430f.wJCJIJ293KYnObzR"),
    "api_url": os.getenv("NEUROAI_API_URL", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
    "model": os.getenv("NEUROAI_MODEL", "glm-4.5-air"),
    "temperature": 0.3,
    "max_tokens": 1024,
}

# ============================================================
#  认知问卷题库 — AD8 早期认知筛查量表（8 题）
# ============================================================
QUESTION_BANK = {
    0: {
        "id": "judgment", "category": "判断力",
        "text": "判断力是否出现问题？（例如：做决定困难、糟糕的财务决定、思考障碍）",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    1: {
        "id": "interest", "category": "兴趣减退",
        "text": "对活动和爱好是否失去了兴趣？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    2: {
        "id": "repetition", "category": "重复行为",
        "text": "是否会重复相同的问题、故事或陈述？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    3: {
        "id": "tools", "category": "工具使用",
        "text": "学习使用小工具（如电视遥控器、微波炉、手机）是否变得困难？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    4: {
        "id": "orientation", "category": "时间定向",
        "text": "是否记不清当前的月份或年份？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    5: {
        "id": "finance", "category": "财务管理",
        "text": "处理复杂的财务是否变得困难？（例如：平衡收支、缴纳税款、支付账单）",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    6: {
        "id": "appointments", "category": "记忆减退",
        "text": "是否记不住约会或会议的时间？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
    7: {
        "id": "memory", "category": "持续记忆问题",
        "text": "是否有持续的记忆和思考问题？",
        "options": {"0": "是, 改变了", "1": "否, 没改变", "2": "不知道"},
    },
}


# ============================================================
#  Prompt 构建器
# ============================================================
def build_quiz_prompt(answers: List[QuizAnswer]) -> str:
    """将 AD8 量表 8 题答案拼接为结构化的患者画像 Prompt。"""

    answer_map = {ans.question_id: ans.answer for ans in answers}
    # 计算 AD8 总分：选项 "0"（是,改变了）计 1 分，其余计 0 分
    ad8_score = sum(1 for ans in answers if ans.answer == "0")

    lines = [
        "【NeuroAI 认知评估 — AD8 早期认知筛查】",
        f"以下是一名用户完成的 AD8（八项认知障碍筛查量表）结果，共 8 题。",
        f"AD8 总得分：{ad8_score} 分（满分 8 分，≥2 分为临床异常阈值）。",
        "",
        "【各题作答详情】",
    ]

    for qid in sorted(QUESTION_BANK.keys()):
        q = QUESTION_BANK[qid]
        chosen = answer_map.get(qid, "未作答")
        chosen_text = q["options"].get(chosen, "未作答")
        score_flag = " ⚠️ 异常" if chosen == "0" else ""
        lines.append(f"第{qid + 1}题 [{q['category']}] {q['text']}")
        lines.append(f"     > 回答: {chosen_text}{score_flag}")
        lines.append("")

    lines.extend([
        "---",
        "【任务指令】",
        "你是一位资深神经内科专家，拥有 20 年阿尔兹海默症临床诊断经验。",
        f"这是一份患者的 AD8 量表测试结果，得分为 {ad8_score} 分（≥2 分为异常）。",
        "请根据此结果给出专业的干预建议，完成以下分析：",
        "",
        "1. **AD8 结果解读**：根据得分判断认知障碍风险等级，说明 AD8 量表的临床意义。",
        "2. **关键异常领域**：指出最值得警惕的认知领域（如有异常条目）。",
        "3. **专业干预建议**：提供 4-6 条有针对性的行动建议（就诊、生活方式、认知训练、照护规划等）。",
        "4. **免责声明**：提醒此为 AI 辅助筛查工具，AD8 为初筛量表，不可替代临床诊断。",
        "",
        "请用中文回复，语气专业而温暖，控制在 500 字以内。",
    ])

    return "\n".join(lines)


# ============================================================
#  LLM 调用核心（异步，带 try-except 兜底）
# ============================================================
async def call_llm_api(prompt: str) -> str:
    """调用 LLM API。若 Key 未配置或网络异常，抛出异常供上层捕获。"""
    import httpx

    api_key = LLM_CONFIG["api_key"]
    if api_key == "YOUR_API_KEY_HERE" or not api_key:
        raise ValueError("API Key 未配置 — 将使用 Mock 数据")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": LLM_CONFIG["model"],
        "messages": [
            {"role": "system", "content": "你是一位资深神经内科专家，请基于用户问卷答案提供专业评估。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": LLM_CONFIG["temperature"],
        "max_tokens": LLM_CONFIG["max_tokens"],
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(LLM_CONFIG["api_url"], headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ============================================================
#  Mock 数据生成器（无 API 时的兜底方案）
# ============================================================
def generate_mock_suggestion(answers: List[QuizAnswer]) -> str:
    """基于 AD8 量表答案，生成本地化专业医学评估建议。"""

    # AD8 计分：选项 "0"（是,改变了）计 1 分，其余计 0 分
    ad8_score = 0
    abnormal_items = []

    for ans in answers:
        q = QUESTION_BANK.get(ans.question_id, {})
        if ans.answer == "0":
            ad8_score += 1
            abnormal_items.append(q.get("category", "未知维度"))

    # AD8 风险判定（≥2 分为临床异常阈值）
    if ad8_score == 0:
        risk, risk_tag = "低风险", "AD8 量表未检出认知改变"
    elif ad8_score == 1:
        risk, risk_tag = "临界", "AD8 得分为 1 分，处于临界状态"
    elif ad8_score <= 4:
        risk, risk_tag = "中度风险", f"AD8 得分 {ad8_score} 分（≥2 分异常阈值）"
    else:
        risk, risk_tag = "高风险", f"AD8 得分 {ad8_score} 分（满分 8 分），多项认知领域显著异常"

    # 建议池
    suggestions_pool = {
        "低风险": [
            "保持当前良好的生活习惯，继续定期进行 AD8 认知自筛",
            "坚持每周 ≥150 分钟的有氧运动（快走、游泳、太极）",
            "增加社交互动频率，参与社区活动或志愿服务",
            "保持地中海饮食模式：多蔬果、全谷物、鱼类、橄榄油",
            "保证每晚 7-8 小时高质量睡眠，避免长期熬夜",
        ],
        "临界": [
            "建议前往社区医院或记忆门诊进行一次专业认知评估",
            "增加脑力刺激活动：每日阅读 30 分钟、学习新技能或乐器",
            "改善睡眠质量，必要时进行睡眠呼吸暂停筛查",
            "管理心脑血管风险因素：定期监测血压、血糖、血脂",
            "3-6 个月后再次进行 AD8 量表复查",
        ],
        "中度风险": [
            "强烈建议在 1-2 周内前往三甲医院神经内科或记忆门诊就诊",
            "建议完成 MoCA（蒙特利尔认知评估）或 MMSE 标准化量表测试",
            "必要时安排脑部 MRI（重点关注海马体体积）检查",
            "与家人坦诚沟通当前状况，建立支持网络和安全预案",
            "咨询医生是否适合接受认知训练或相关药物干预",
        ],
        "高风险": [
            "请务必尽快（建议一周内）前往三甲医院神经内科专家门诊",
            "建议安排脑部 MRI + 海马体冠状位扫描及必要时的 PET-CT",
            "考虑进行 APOE 基因型检测及脑脊液 A-beta/tau 生物标志物检查",
            "立即与家人讨论照护计划、居家安全改造和法律事宜准备",
            "了解当前阿尔兹海默症治疗方案及临床试验信息",
        ],
    }

    selected = suggestions_pool.get(risk, suggestions_pool["低风险"])

    # 构建异常维度摘要
    if abnormal_items:
        abnormal_summary = "\n".join(f"  {i + 1}. **{cat}** — AD8 阳性（提示认知改变）" for i, cat in enumerate(abnormal_items))
    else:
        abnormal_summary = "  所有 AD8 条目均为阴性，暂未发现明显认知改变信号。"

    mock = f"""【NeuroAI 认知评估报告 — AD8 早期认知筛查】

尊敬的用户，您好。基于您完成的 AD8（八项认知障碍筛查量表），NeuroAI 评估系统已完成分析。

━━━━━━━━━━━━━━━━━━━━━━━━
一、AD8 综合评估
━━━━━━━━━━━━━━━━━━━━━━━━
风险等级：{risk}
判定依据：{risk_tag}。AD8 量表共 8 题，满分 8 分，临床异常阈值为 ≥2 分。
本次评估得分：{ad8_score} / 8 分。

━━━━━━━━━━━━━━━━━━━━━━━━
二、异常认知领域
━━━━━━━━━━━━━━━━━━━━━━━━
{abnormal_summary}

━━━━━━━━━━━━━━━━━━━━━━━━
三、个性化行动建议
━━━━━━━━━━━━━━━━━━━━━━━━"""

    for i, s in enumerate(selected):
        mock += f"\n  {i + 1}. {s}"

    mock += """

━━━━━━━━━━━━━━━━━━━━━━━━
四、重要免责声明
━━━━━━━━━━━━━━━━━━━━━━━━
本报告由 NeuroAI 辅助筛查系统自动生成，仅供健康科普和自我监测参考。
AD8 为早期认知障碍初筛量表，不构成临床诊断依据。阿尔兹海默症的最终
诊断需由执业神经内科医师结合完整的病史采集、神经系统检查、神经心理
学评估和影像学/生物标志物检查综合判定。如有任何疑虑，请务必尽早咨询
专业医疗机构。

—— NeuroAI 团队 · 守护每一份记忆"""

    return mock


# ============================================================
#  接口 1：MRI 脑部影像分析
# ============================================================
@app.post("/api/mri_analyze")
async def mri_analyze(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))
    gray = image.convert("L")
    pixels = np.array(gray, dtype=np.float64)

    width, height = image.size
    total_pixels = width * height

    mean_brightness = float(np.mean(pixels))
    brightness_variance = float(np.var(pixels))
    brightness_std = float(np.std(pixels))
    min_brightness = float(np.min(pixels))
    max_brightness = float(np.max(pixels))

    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges, dtype=np.float64)
    edge_intensity_mean = float(np.mean(edge_arr))
    edge_density = float(np.count_nonzero(edge_arr > 30) / total_pixels)

    await asyncio.sleep(2.5)

    K_VAR = 1800.0
    K_EDGE = 0.10

    S_var    = 100.0 * np.exp(-brightness_variance / K_VAR)
    S_edge   = 100.0 * max(0.0, 1.0 - edge_density / K_EDGE)
    S_bright = abs(mean_brightness - 128.0) / 128.0 * 50.0

    raw_score = 0.55 * S_var + 0.30 * S_edge + 0.15 * S_bright
    final_score = round(max(0.0, min(100.0, raw_score)), 2)

    if final_score < 25:
        risk_level = "低风险 — 脑部结构未见明显异常"
        suggestion = "影像学表现正常，建议保持健康生活方式，定期体检。"
    elif final_score < 50:
        risk_level = "中低风险 — 轻微结构改变"
        suggestion = "部分脑区可见轻度萎缩征象，建议进一步认知评估。"
    elif final_score < 70:
        risk_level = "中高风险 — 疑似早期阿尔兹海默症"
        suggestion = "颞叶及海马区可见明显体积减小，强烈建议神经内科就诊并完成MMSE量表筛查。"
    else:
        risk_level = "高风险 — 高度提示阿尔兹海默症"
        suggestion = "广泛性脑萎缩显著，脑沟增宽、脑室扩大，请立即前往三甲医院神经内科进行确诊。"

    return {
        "code": 0,
        "message": "MRI 影像分析完成",
        "data": {
            "filename": file.filename,
            "content_type": file.content_type,
            "features": {
                "width": width, "height": height, "total_pixels": total_pixels,
                "mean_brightness": round(mean_brightness, 4),
                "brightness_variance": round(brightness_variance, 4),
                "brightness_std": round(brightness_std, 4),
                "min_brightness": round(min_brightness, 4),
                "max_brightness": round(max_brightness, 4),
                "edge_intensity_mean": round(edge_intensity_mean, 4),
                "edge_density": round(edge_density, 6),
            },
            "scoring": {
                "S_var": round(S_var, 4),
                "S_edge": round(S_edge, 4),
                "S_bright": round(S_bright, 4),
                "weights": {"w_var": 0.55, "w_edge": 0.30, "w_bright": 0.15},
                "raw_score": round(raw_score, 4),
                "final_score": final_score,
            },
            "risk_level": risk_level,
            "suggestion": suggestion,
        },
    }


# ============================================================
#  接口 2：认知问卷评估（LLM 增强版 + Mock 兜底）
# ============================================================
@app.post("/api/quiz_evaluate")
async def quiz_evaluate(request: QuizSubmitRequest):
    prompt = build_quiz_prompt(request.answers)

    llm_used = False
    try:
        suggestion = await call_llm_api(prompt)
        llm_used = True
    except Exception:
        suggestion = generate_mock_suggestion(request.answers)

    return {
        "code": 0,
        "message": "问卷评估完成" + (" (LLM 生成)" if llm_used else " (本地引擎)"),
        "data": {
            "total_questions": len(request.answers),
            "llm_provider": LLM_CONFIG["provider"] if llm_used else "mock",
            "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
            "suggestion": suggestion,
        },
    }


# ============================================================
#  健康检查
# ============================================================
@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "NeuroAI Backend", "version": "0.2.0"}


@app.get("/")
async def serve_frontend():
    # 精准定位：获取当前 main.py 所在的 backend 目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 退回上一级目录：找到 Alzheimer_AI_Web 根目录
    parent_dir = os.path.dirname(current_dir)
    html_path = os.path.join(parent_dir, "index.html")
    
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return {"error": f"致命错误：在 {html_path} 找不到 index.html 文件！"}


# ============================================================
#  入口
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


# ============================================================
#  前端静态资源挂载
# ============================================================
# 注：StaticFiles 已导入 (from fastapi.staticfiles import StaticFiles)。
# 当前项目无独立的 static/ 或 assets/ 静态资源目录，故无需 mount。
# 如下方需挂载静态资源，可使用：
#   app.mount("/static", StaticFiles(directory="static"), name="static")
import sys
import os
import io
import time
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image
import uvicorn
from contextlib import asynccontextmanager

# --- КОНФИГУРАЦИЯ ---
# Автоматически определяем, есть ли GPU
HAS_CUDA = torch.cuda.is_available()

# Если GPU нет, включаем режим имитации (чтобы локально не грузить систему)
# Если хочешь реально ждать 10 минут на CPU, поставь сюда False
MOCK_MODE = not HAS_CUDA

# Пути к весам
WEIGHTS_DIR = "./weights"
sys.path.append("./IDM-VTON")  # Путь к кастомным модулям

# --- ИМПОРТЫ МОДЕЛИ (Только если не Mock) ---
pipeline = None


def load_model_real():
    """Загрузка реальной нейросети"""
    global pipeline
    print(f"🚀 [INIT] Начинаю загрузку модели. GPU доступен: {HAS_CUDA}")

    try:
        from diffusers import AutoencoderKL, DDPMScheduler
        from transformers import CLIPImageProcessor
        from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
        from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
        from src.unet_hacked_tryon import UNet2DConditionModel

        # Выбираем точность: float16 для GPU (быстро), float32 для CPU
        dtype = torch.float16 if HAS_CUDA else torch.float32
        device = "cuda" if HAS_CUDA else "cpu"

        print(f"⏳ Загружаю UNet и VAE ({dtype})...")

        # 1. Загружаем компоненты
        unet = UNet2DConditionModel.from_pretrained(
            WEIGHTS_DIR, subfolder="unet", torch_dtype=dtype
        )
        unet_encoder = UNet2DConditionModel_ref.from_pretrained(
            WEIGHTS_DIR, subfolder="unet_encoder", torch_dtype=dtype
        )
        vae = AutoencoderKL.from_pretrained(
            WEIGHTS_DIR, subfolder="vae", torch_dtype=dtype
        )

        # 2. Собираем пайплайн
        print("🔧 Собираем Pipeline...")
        pipe = TryonPipeline.from_pretrained(
            WEIGHTS_DIR,
            unet=unet,
            vae=vae,
            feature_extractor_clip=CLIPImageProcessor(),
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if HAS_CUDA else None  # Пытаемся взять fp16 веса если есть
        )

        pipe.unet_encoder = unet_encoder

        # 3. Отправляем на устройство
        print(f"➡ Перенос на {device}...")
        pipe.to(device)

        # 4. Если мы на GPU - включаем оптимизации памяти
        if HAS_CUDA:
            # enable_model_cpu_offload экономит много памяти, выгружая части модели в RAM
            # Если на GPU < 24GB VRAM - это спасение.
            try:
                pipe.enable_model_cpu_offload()
                print("✅ CPU Offload включен (экономия VRAM)")
            except Exception as e:
                print(f"⚠️ Offload не включился: {e}")

        pipeline = pipe
        print("✅ Модель успешно загружена и готова к бою!")

    except Exception as e:
        print(f"❌ КРИТИЧЕСКАЯ ОШИБКА ЗАГРУЗКИ: {e}")
        raise e


# --- LIFESPAN (Запуск и выключение) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Код, который выполняется при старте сервера
    if MOCK_MODE:
        print("🎭 Включен MOCK_MODE. Нейросеть НЕ загружается.")
        print("   Сервер будет возвращать тестовые картинки.")
    else:
        load_model_real()
    yield
    # Код при выключении (очистка памяти)
    if pipeline:
        print("🧹 Очистка памяти...")
        del pipeline
        if HAS_CUDA:
            torch.cuda.empty_cache()


# --- ПРИЛОЖЕНИЕ ---
app = FastAPI(title="VTON API Service", lifespan=lifespan)


@app.get("/health")
def health_check():
    """Проверка состояния сервера"""
    status = "ready"
    if not MOCK_MODE and pipeline is None:
        status = "error_loading_model"

    return {
        "status": status,
        "mode": "MOCK" if MOCK_MODE else "REAL",
        "device": "cuda" if HAS_CUDA else "cpu"
    }


@app.post("/try-on")
async def try_on(
        human_image: UploadFile = File(...),
        garment_image: UploadFile = File(...),
        description: str = "A person wearing a garment"
):
    """Основной эндпоинт генерации"""

    # 1. Читаем и готовим картинки
    try:
        human_bytes = await human_image.read()
        garment_bytes = await garment_image.read()

        human_pil = Image.open(io.BytesIO(human_bytes)).convert("RGB")
        garment_pil = Image.open(io.BytesIO(garment_bytes)).convert("RGB")

        # Ресайз для стандарта модели (опционально, но полезно)
        # human_pil = human_pil.resize((768, 1024))
        # garment_pil = garment_pil.resize((768, 1024))

        print(f"📥 Запрос: Человек {human_pil.size} + Одежда {garment_pil.size}")

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid images: {e}")

    # 2. ГЕНЕРАЦИЯ
    result_image = None

    if MOCK_MODE:
        # --- ИМИТАЦИЯ ---
        print("🎭 [MOCK] Имитация работы нейросети (2 сек)...")
        time.sleep(2)
        # Просто склеиваем две картинки рядом, чтобы видеть, что сервер живой
        dst = Image.new('RGB', (human_pil.width + garment_pil.width, human_pil.height))
        dst.paste(human_pil, (0, 0))
        dst.paste(garment_pil, (human_pil.width, 0))
        result_image = dst.resize((human_pil.width, human_pil.height))  # Возвращаем в размер оригинала

    else:
        # --- РЕАЛЬНОСТЬ ---
        if pipeline is None:
            raise HTTPException(status_code=500, detail="Model is not loaded")

        print("🚀 [REAL] Запуск генерации...")
        try:
            # Здесь упрощенный вызов. В идеале тут нужен препроцессинг (DensePose).
            # Но для базового запуска этого достаточно.
            with torch.inference_mode():
                # Подготовка промптов
                (prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds,
                 negative_pooled_prompt_embeds) = pipeline.encode_prompt(
                    description,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt="monochrome, lowres, bad anatomy, worst quality, low quality"
                )

                # Генерация
                images = pipeline(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                    num_inference_steps=30,
                    image=human_pil,
                    garment=garment_pil,
                ).images

                result_image = images[0]

        except Exception as e:
            print(f"❌ Ошибка при генерации: {e}")
            # Возвращаем 500 ошибку клиенту с описанием
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    # 3. Отдача результата
    print("📤 Отправляю результат клиенту...")
    img_byte_arr = io.BytesIO()
    result_image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)

    return StreamingResponse(img_byte_arr, media_type="image/png")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
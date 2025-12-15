# 1. Берем официальный образ PyTorch
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

# 2. Устанавливаем системные утилиты
# !!! ВАЖНО: Добавили build-essential, g++, gcc, ninja-build для сборки Detectron2
RUN apt-get update && apt-get install -y \
    git \
    wget \
    build-essential \
    g++ \
    gcc \
    ninja-build \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 3. Создаем рабочую папку
WORKDIR /app

# 4. Копируем файл с зависимостями
COPY requirements.txt .

# 5. Устанавливаем Detectron2
# Теперь у него есть g++, и он должен собраться без ошибок
RUN python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# 6. Ставим остальные библиотеки
RUN pip install --no-cache-dir -r requirements.txt

# 7. Копируем проект
COPY IDM-VTON/ ./IDM-VTON/

CMD ["/bin/bash"]
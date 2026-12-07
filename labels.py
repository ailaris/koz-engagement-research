"""
labels.py
---------
Разбор CSV-разметки DAiSEE (файлы вида TrainLabels.csv / ValidationLabels.csv /
TestLabels.csv, которые идут вместе с датасетом).

Формат CSV в DAiSEE:
    ClipID, Boredom, Engagement, Confusion, Frustration
    110001.mp4, 0, 2, 0, 0

Значения — уровни 0..3 (very low..very high) для каждого из 4 аффективных
состояний. Для задачи Köz нас интересует прежде всего колонка Engagement,
но код сохраняет все четыре — они пригодятся, если захотите потом
расширить модель до мультизадачной (multi-task), как в части
рассмотренных в статье работ.

Этот модуль намеренно не зависит от torch/tensorflow, чтобы его можно
было протестировать и использовать где угодно (в т.ч. прямо здесь,
без GPU-окружения).
"""

import csv
import os
from collections import namedtuple

ClipLabel = namedtuple("ClipLabel", ["clip_id", "boredom", "engagement", "confusion", "frustration"])


def load_labels_csv(csv_path):
    """Возвращает dict: video_id (без расширения) -> ClipLabel."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Не найден файл разметки: {csv_path}. "
            f"Он должен идти вместе со скачанным DAiSEE (TrainLabels.csv и т.п.)."
        )

    labels = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # в разных версиях DAiSEE названия колонок встречаются с разным регистром/пробелами
        fieldmap = {k.strip().lower(): k for k in reader.fieldnames}

        def col(row, name):
            return row[fieldmap[name]].strip()

        for row in reader:
            clip_file = col(row, "clipid")
            video_id = os.path.splitext(clip_file)[0]
            labels[video_id] = ClipLabel(
                clip_id=video_id,
                boredom=int(col(row, "boredom")),
                engagement=int(col(row, "engagement")),
                confusion=int(col(row, "confusion")),
                frustration=int(col(row, "frustration")),
            )
    return labels


def frame_path_to_video_id(frame_filename):
    """
    Имена кадров из preprocess.py выглядят как '<video_id>_f000123.png'.
    Эта функция восстанавливает video_id, чтобы найти метку в labels dict.
    """
    stem = os.path.splitext(os.path.basename(frame_filename))[0]
    return stem.rsplit("_f", 1)[0]


def frame_path_to_index(frame_filename):
    """Возвращает числовой индекс кадра из имени '<video_id>_f000123.png' -> 123."""
    stem = os.path.splitext(os.path.basename(frame_filename))[0]
    return int(stem.rsplit("_f", 1)[1])


def group_frames_by_video(faces_dir, filenames=None):
    """
    Группирует имена файлов-кадров по video_id и сортирует внутри
    каждого видео по номеру кадра. Нужно для модели Fusion (нужна пара
    "текущий кадр + предыдущий кадр" одного и того же видео).

    filenames можно передать напрямую (список), иначе читается из faces_dir.
    Возвращает dict: video_id -> [(frame_idx, filename), ...] (по возрастанию).
    """
    if filenames is None:
        filenames = [f for f in os.listdir(faces_dir) if f.lower().endswith(".png")]

    groups = {}
    for fname in filenames:
        vid = frame_path_to_video_id(fname)
        idx = frame_path_to_index(fname)
        groups.setdefault(vid, []).append((idx, fname))

    for vid in groups:
        groups[vid].sort(key=lambda t: t[0])
    return groups


def build_consecutive_pairs(faces_dir, filenames=None):
    """
    Строит список (prev_filename_or_None, curr_filename) для каждого кадра
    каждого видео: prev — предыдущий по времени кадр ТОГО ЖЕ видео (может
    быть None для самого первого кадра — тогда motion-ветка модели Fusion
    получит нулевую разницу, что означает "данных о движении пока нет").
    """
    groups = group_frames_by_video(faces_dir, filenames)
    pairs = []
    for vid, frames in groups.items():
        prev_fname = None
        for idx, fname in frames:
            pairs.append((prev_fname, fname))
            prev_fname = fname
    return pairs


if __name__ == "__main__":
    # мини-самотест на игрушечном CSV, без реального DAiSEE
    import tempfile

    sample_csv = "ClipID,Boredom,Engagement,Confusion, Frustration \n" \
                 "110001.mp4,0,2,0,0\n" \
                 "110002.mp4,1,3,1,0\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tf:
        tf.write(sample_csv)
        tmp_path = tf.name

    labels = load_labels_csv(tmp_path)
    assert labels["110001"].engagement == 2
    assert labels["110002"].boredom == 1
    assert frame_path_to_video_id("110001_f000123.png") == "110001"
    print("labels.py: все проверки прошли успешно")
    print(labels)

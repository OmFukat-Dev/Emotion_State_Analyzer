import numpy as np

EMOTION_CLASSES = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']


def _softmax_np(x: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / (np.sum(exp_x) + 1e-12)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _has_content(arr: np.ndarray) -> bool:
    if arr is None:
        return False
    a = np.asarray(arr)
    return a.size > 0 and not np.allclose(a, 0)


def audio_scores(audio_feats: np.ndarray):
    scores = np.full(len(EMOTION_CLASSES), 0.05, dtype=np.float32)
    if audio_feats is None or np.asarray(audio_feats).size == 0:
        scores[EMOTION_CLASSES.index('neutral')] += 0.4
        return scores

    a = np.asarray(audio_feats, dtype=np.float32)
    if np.allclose(a, 0):
        scores[EMOTION_CLASSES.index('neutral')] += 0.6
        return scores

    # Enhanced audio emotion detection
    energy = float(np.mean(np.abs(a)))
    variability = float(np.std(a))
    peak = float(np.percentile(np.abs(a), 95))
    zero_crossing_rate = np.sum(np.diff(np.sign(a)) != 0) / len(a)
    spectral_centroid = np.mean(np.abs(a), axis=0) if a.ndim == 2 else float(np.mean(np.abs(a)))
    mfcc_mean = float(np.mean(a)) if a.ndim == 1 else float(np.mean(a[:, :13]))

    # Improved emotion mapping
    activity = _sigmoid((energy + variability - 15.0) / 10.0)
    intensity = _sigmoid((peak - 25.0) / 12.0)
    dynamics = _sigmoid((variability - 10.0) / 8.0)
    
    # High energy + high variability = anger/excitement
    if energy > 30 and variability > 15:
        scores[EMOTION_CLASSES.index('anger')] += 1.2 * activity
        scores[EMOTION_CLASSES.index('surprise')] += 0.8 * intensity
    
    # Low energy + low dynamics = sadness
    if energy < 15 and dynamics < 0.3:
        scores[EMOTION_CLASSES.index('sadness')] += 1.1 * (1.0 - activity)
        scores[EMOTION_CLASSES.index('neutral')] += 0.7 * (1.0 - dynamics)
    
    # High energy + positive spectral = joy
    if energy > 20 and mfcc_mean > 0:
        scores[EMOTION_CLASSES.index('joy')] += 1.0 * activity * (1.0 - dynamics)
    
    # Rapid changes = surprise
    if zero_crossing_rate > 0.1 and intensity > 0.5:
        scores[EMOTION_CLASSES.index('surprise')] += 0.9 * intensity
    
    # Fear detection
    if variability > 20 and energy < 25:
        scores[EMOTION_CLASSES.index('fear')] += 0.8 * dynamics
    
    # Disgust detection
    if spectral_centroid > 50 and variability < 10:
        scores[EMOTION_CLASSES.index('disgust')] += 0.6 * (1.0 - activity)
    
    return scores


def visual_scores(visual_feats: np.ndarray):
    scores = np.full(len(EMOTION_CLASSES), 0.05, dtype=np.float32)
    if visual_feats is None or np.asarray(visual_feats).size == 0:
        scores[EMOTION_CLASSES.index('neutral')] += 0.4
        return scores

    frames = np.asarray(visual_feats, dtype=np.float32)
    if np.allclose(frames, 0):
        scores[EMOTION_CLASSES.index('neutral')] += 0.6
        return scores
    if frames.ndim == 3:
        frames = np.expand_dims(frames, axis=0)

    # Enhanced visual emotion detection
    brightness = float(frames.mean())
    contrast = float(np.std(frames))
    motion_intensity = float(np.mean(np.abs(np.diff(frames, axis=0)))) if frames.shape[0] > 1 else 0.0
    face_area_ratio = float(np.sum(frames > 50) / frames.size) if frames.size > 0 else 0.0
    
    # Emotion mapping based on visual features
    bright_signal = _sigmoid((brightness - 120.0) / 20.0)
    dark_signal = _sigmoid((100.0 - brightness) / 15.0)
    contrast_signal = _sigmoid((contrast - 30.0) / 25.0)
    motion_signal = _sigmoid((motion_intensity - 15.0) / 10.0)
    
    # High brightness + high contrast = joy/excitement
    if brightness > 140 and contrast > 40:
        scores[EMOTION_CLASSES.index('joy')] += 1.2 * bright_signal
        scores[EMOTION_CLASSES.index('surprise')] += 0.8 * contrast_signal
    
    # Low brightness + low motion = sadness
    if brightness < 80 and motion_intensity < 10:
        scores[EMOTION_CLASSES.index('sadness')] += 1.1 * dark_signal * (1.0 - motion_signal)
        scores[EMOTION_CLASSES.index('neutral')] += 0.7 * (1.0 - motion_signal)
    
    # High motion + high contrast = anger
    if motion_intensity > 25 and contrast > 50:
        scores[EMOTION_CLASSES.index('anger')] += 1.0 * motion_signal * contrast_signal
    
    # Sudden motion = surprise
    if motion_intensity > 20 and face_area_ratio > 0.3:
        scores[EMOTION_CLASSES.index('surprise')] += 0.9 * motion_signal
    
    # Fear detection (low light + high motion)
    if brightness < 60 and motion_intensity > 30:
        scores[EMOTION_CLASSES.index('fear')] += 0.7 * motion_intensity * dark_signal
    
    # Disgust detection (unusual patterns)
    if contrast > 60 and face_area_ratio < 0.1:
        scores[EMOTION_CLASSES.index('disgust')] += 0.6 * contrast_signal
    
    return scores


def hybrid_emotion_probabilities(text_probs: np.ndarray, visual_feats: np.ndarray, audio_feats: np.ndarray):
    has_text = text_probs is not None and np.asarray(text_probs).size == len(EMOTION_CLASSES)
    has_audio = _has_content(audio_feats)
    has_visual = _has_content(visual_feats)

    raw_weights = np.array([
        0.65 if has_text else 0.0,
        0.20 if has_audio else 0.0,
        0.15 if has_visual else 0.0,
    ], dtype=np.float32)
    if float(raw_weights.sum()) <= 1e-8:
        raw_weights = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    weights = raw_weights / raw_weights.sum()

    text_component = np.asarray(text_probs, dtype=np.float32) if has_text else np.full(len(EMOTION_CLASSES), 1.0 / len(EMOTION_CLASSES), dtype=np.float32)
    scores = (
        weights[0] * text_component
        + weights[1] * audio_scores(audio_feats)
        + weights[2] * visual_scores(visual_feats)
    )
    return _softmax_np(scores)

"""Augmentação humana — eu (Claude) a fingir que sou a Inês ou a Beatriz a
cronometrar painéis à mão. Sem modelos. Sem fórmulas paramétricas. Só
intuição construída a partir dos 8 painéis reais.

Cada painel sintético foi pensado individualmente:
  - geometria credível (variações que não estão no dataset real)
  - tempos por micro-op baseados em comparação visual com painéis reais
    similares + ajustes pelo que sei sobre o impacto de:
        • largura/perímetro → op 8 (aparafusar) é o que mais escala
        • entalhes → op 4 (medições) sobe muito
        • zona húmida → ligeiro overhead em ops 3, 5
        • porta → overhead grande em op 3 (fixar)
        • placagem dupla → duplica op 8, adiciona op 11

Cenários cobertos:
  - PICUA-style "normais" com largura variada
  - ECOCIAF-style (códigos novos)
  - Edge cases: painéis pequenos, painéis com entalhes, sem placagem dupla
  - Outliers reais (operador novo, impressora encravada, painel difícil)

Para escalar 50→1000 obs sintéticas, cada "painel template" é replicado N
vezes com perturbação temporal ±15% (simulando variabilidade entre operadores
diferentes a cronometrar o MESMO painel — exactamente o que Inês ou Beatriz
fariam se temporizassem o mesmo painel 30× cada um).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "training" / "benchmark"
SIZES = [50, 100, 200, 500, 1000]
SEED = 42

# ---------------------------------------------------------------------------
# PAINÉIS HAND-CRAFTED
# Cada entrada: dict com geometria + lista de {op: dur_typical}
# Os tempos são MEUS (Claude) — derivados de inspeccionar a matriz painel×op
# dos reais, não de qualquer modelo.
# ---------------------------------------------------------------------------

PANELS = [

# --- 1-12: PICUA-style, largura variável -----------------------------------
{
    "id": "HUM_PCL_narrow", "codigo": "PCL", "h": 2224, "w": 580,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # PCL01K real (w=608) tinha op8=101s. Mais estreito → menos.
    "t": {1: 16, 2: 38, 3: 28, 4: 13, 5: 25, 6: 28, 7: 70, 8: 92,
          9: 12, 10: 5, 11: 26, 12: 25, 13: 14},
},
{
    "id": "HUM_PCL_mid1", "codigo": "PCL", "h": 2224, "w": 750,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 18, 2: 39, 3: 30, 4: 14, 5: 28, 6: 30, 7: 78, 8: 120,
          9: 14, 10: 8, 11: 27, 12: 22, 13: 18},
},
{
    "id": "HUM_PCL_mid2", "codigo": "PCL", "h": 2224, "w": 900,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 20, 2: 41, 3: 30, 4: 14, 5: 30, 6: 32, 7: 85, 8: 145,
          9: 15, 10: 10, 11: 28, 12: 24, 13: 22},
},
{
    "id": "HUM_PCL_wide", "codigo": "PCL", "h": 2224, "w": 1300,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # Mais largo que PCL02K (1208 → 235s) extrapolado.
    "t": {1: 25, 2: 44, 3: 35, 4: 16, 5: 34, 6: 36, 7: 110, 8: 260,
          9: 22, 10: 18, 11: 31, 12: 22, 13: 38},
},
{
    "id": "HUM_PG_small", "codigo": "PG", "h": 2224, "w": 500,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    # PG04K (w=608) tinha op8=124s. Mais estreito ainda.
    "t": {1: 15, 2: 28, 3: 30, 4: 8, 5: 50, 6: 22, 7: 55, 8: 95,
          9: 16, 10: 6, 11: 24, 12: 16, 13: 14},
},
{
    "id": "HUM_PG_mid", "codigo": "PG", "h": 2224, "w": 900,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    "t": {1: 19, 2: 33, 3: 38, 4: 12, 5: 47, 6: 32, 7: 60, 8: 145,
          9: 17, 10: 11, 11: 28, 12: 20, 13: 30},
},
{
    "id": "HUM_PCT_narrow", "codigo": "PCT", "h": 2224, "w": 700,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 15, 2: 65, 3: 19, 4: 16, 5: 30, 6: 42, 7: 40, 8: 85,
          9: 11, 10: 8, 11: 24, 12: 18, 13: 12},
},
{
    "id": "HUM_PCT_wide", "codigo": "PCT", "h": 2224, "w": 1300,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 22, 2: 80, 3: 22, 4: 22, 5: 33, 6: 55, 7: 60, 8: 175,
          9: 16, 10: 16, 11: 27, 12: 20, 13: 28},
},
{
    "id": "HUM_PS_basic", "codigo": "PS", "h": 2224, "w": 800,
    "nm": 3, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 14, 2: 34, 3: 38, 4: 15, 5: 36, 6: 34, 7: 32, 8: 122,
          9: 14, 10: 9, 11: 28, 12: 16, 13: 18},
},
{
    "id": "HUM_PS_wide", "codigo": "PS", "h": 2224, "w": 1100,
    "nm": 3, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 18, 2: 38, 3: 44, 4: 18, 5: 40, 6: 40, 7: 38, 8: 165,
          9: 17, 10: 14, 11: 30, 12: 17, 13: 27},
},
{
    "id": "HUM_PL_small", "codigo": "PL", "h": 2224, "w": 800,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    # PL01K (w=1200) → op8=225s. Mais estreito → menos.
    "t": {1: 30, 2: 32, 3: 52, 4: 16, 5: 24, 6: 32, 7: 60, 8: 145,
          9: 30, 10: 28, 11: 32, 12: 28, 13: 30},
},
{
    "id": "HUM_PCK_wide", "codigo": "PCK", "h": 2224, "w": 1100,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 70,
    # PCK02K (w=872) → op8=135s. Mais largo.
    "t": {1: 40, 2: 80, 3: 38, 4: 18, 5: 40, 6: 60, 7: 175, 8: 175,
          9: 26, 10: 24, 11: 26, 12: 32, 13: 28},
},

# --- 13-20: ECOCIAF-style (códigos similares, mas perfis mais finos) -------
{
    "id": "HUM_ECO_PCT_a", "codigo": "PCT", "h": 2173, "w": 850,
    "nm": 3, "nr": 2, "placas": 1, "dupla": False, "entalhes": True,
    "zhumid": True, "perfil_w": 48,
    # ECOCIAF: NÃO dupla → op8 ÷2; tem entalhes → op4 ↑↑
    "t": {1: 22, 2: 45, 3: 28, 4: 30, 5: 48, 6: 18, 7: 25, 8: 78,
          9: 11, 10: 16, 11: 0.001, 12: 13, 13: 14},  # op 11 só se dupla
},
{
    "id": "HUM_ECO_PCT_b", "codigo": "PCT", "h": 2173, "w": 1000,
    "nm": 3, "nr": 2, "placas": 1, "dupla": False, "entalhes": True,
    "zhumid": True, "perfil_w": 48,
    "t": {1: 25, 2: 50, 3: 32, 4: 32, 5: 48, 6: 20, 7: 27, 8: 92,
          9: 12, 10: 16, 11: 0.001, 12: 14, 13: 16},
},
{
    "id": "HUM_ECO_PG_a", "codigo": "PG", "h": 2173, "w": 900,
    "nm": 3, "nr": 2, "placas": 1, "dupla": False, "entalhes": False,
    "zhumid": False, "perfil_w": 48,
    "t": {1: 18, 2: 45, 3: 30, 4: 22, 5: 32, 6: 20, 7: 18, 8: 78,
          9: 14, 10: 9, 11: 0.001, 12: 8, 13: 12},
},
{
    "id": "HUM_ECO_PG_b", "codigo": "PG", "h": 2173, "w": 1150,
    "nm": 4, "nr": 2, "placas": 1, "dupla": False, "entalhes": False,
    "zhumid": False, "perfil_w": 48,
    "t": {1: 22, 2: 52, 3: 35, 4: 26, 5: 35, 6: 22, 7: 22, 8: 95,
          9: 16, 10: 11, 11: 0.001, 12: 8, 13: 14},
},
{
    "id": "HUM_ECO_PCL_a", "codigo": "PCL", "h": 2173, "w": 750,
    "nm": 3, "nr": 2, "placas": 1, "dupla": False, "entalhes": False,
    "zhumid": True, "perfil_w": 48,
    "t": {1: 16, 2: 38, 3: 26, 4: 14, 5: 26, 6: 18, 7: 22, 8: 68,
          9: 11, 10: 7, 11: 0.001, 12: 12, 13: 14},
},
{
    "id": "HUM_ECO_PCK_a", "codigo": "PCK", "h": 2173, "w": 1050,
    "nm": 4, "nr": 2, "placas": 1, "dupla": False, "entalhes": False,
    "zhumid": True, "perfil_w": 70,
    "t": {1: 38, 2: 65, 3: 36, 4: 22, 5: 38, 6: 30, 7: 78, 8: 105,
          9: 22, 10: 18, 11: 0.001, 12: 22, 13: 20},
},
{
    "id": "HUM_ECO_PS_a", "codigo": "PS", "h": 2173, "w": 850,
    "nm": 3, "nr": 3, "placas": 1, "dupla": False, "entalhes": True,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 15, 2: 35, 3: 40, 4: 38, 5: 38, 6: 22, 7: 26, 8: 84,
          9: 13, 10: 8, 11: 0.001, 12: 14, 13: 17},
},
{
    "id": "HUM_ECO_PL_a", "codigo": "PL", "h": 2173, "w": 950,
    "nm": 3, "nr": 2, "placas": 1, "dupla": False, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 32, 2: 34, 3: 56, 4: 18, 5: 22, 6: 22, 7: 30, 8: 88,
          9: 28, 10: 24, 11: 0.001, 12: 22, 13: 28},
},

# --- 21-28: EDGE cases ------------------------------------------------------
{
    "id": "HUM_EDGE_porta", "codigo": "PCT", "h": 2224, "w": 950,
    "nm": 4, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46, "porta": True,
    # Porta → op3 sobe MUITO (precisa de moldura)
    "t": {1: 25, 2: 50, 3: 70, 4: 18, 5: 35, 6: 35, 7: 60, 8: 145,
          9: 18, 10: 12, 11: 28, 12: 20, 13: 22},
},
{
    "id": "HUM_EDGE_2placas", "codigo": "PCL", "h": 2224, "w": 900,
    "nm": 3, "nr": 2, "placas": 2, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # 2 placas por face × dupla = 4 placas → op 6,8 dobram
    "t": {1: 20, 2: 41, 3: 30, 4: 14, 5: 30, 6: 65, 7: 90, 8: 280,
          9: 15, 10: 11, 11: 28, 12: 24, 13: 32},
},
{
    "id": "HUM_EDGE_grande", "codigo": "PG", "h": 2400, "w": 1500,
    "nm": 4, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    # Painel grande extremo
    "t": {1: 28, 2: 55, 3: 45, 4: 22, 5: 60, 6: 48, 7: 95, 8: 285,
          9: 28, 10: 22, 11: 35, 12: 22, 13: 45},
},
{
    "id": "HUM_EDGE_pequenino", "codigo": "PCL", "h": 1800, "w": 450,
    "nm": 2, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # Painel pequeno
    "t": {1: 13, 2: 26, 3: 22, 4: 10, 5: 20, 6: 22, 7: 35, 8: 75,
          9: 10, 10: 5, 11: 22, 12: 16, 13: 12},
},
{
    "id": "HUM_EDGE_entalhes_pesados", "codigo": "PS", "h": 2224, "w": 1100,
    "nm": 3, "nr": 3, "placas": 1, "dupla": True, "entalhes": True,
    "zhumid": True, "perfil_w": 70, "furos_raia": 2,
    # Entalhes + zona húmida + furos → op 4, 7 disparam
    "t": {1: 22, 2: 38, 3: 50, 4: 55, 5: 42, 6: 38, 7: 95, 8: 175,
          9: 17, 10: 14, 11: 30, 12: 17, 13: 25},
},
{
    "id": "HUM_EDGE_perfil_grosso", "codigo": "PL", "h": 2224, "w": 1000,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 100,  # mais grosso que tudo no real
    "t": {1: 40, 2: 45, 3: 65, 4: 22, 5: 32, 6: 38, 7: 75, 8: 175,
          9: 35, 10: 32, 11: 36, 12: 30, 13: 32},
},
{
    "id": "HUM_EDGE_tecto", "codigo": "PCT", "h": 1200, "w": 2200,
    "nm": 5, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46, "tecto": True,
    # Tecto: largo, painel deitado, ergonomia ↓
    "t": {1: 30, 2: 75, 3: 30, 4: 28, 5: 40, 6: 55, 7: 90, 8: 245,
          9: 18, 10: 16, 11: 30, 12: 22, 13: 38},
},

# --- 29-35: OUTLIERS (situações reais que dão tempos atípicos) -------------
{
    "id": "HUM_OUT_operador_lento", "codigo": "PCL", "h": 2224, "w": 900,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # Operador novo, +60% em tudo
    "t": {1: 32, 2: 66, 3: 48, 4: 22, 5: 45, 6: 51, 7: 130, 8: 230,
          9: 24, 10: 16, 11: 35, 12: 38, 13: 32},
},
{
    "id": "HUM_OUT_impressora_encrava", "codigo": "PG", "h": 2224, "w": 1000,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    # Impressora encrava (como PG02K real op12=158s)
    "t": {1: 19, 2: 36, 3: 35, 4: 13, 5: 32, 6: 33, 7: 58, 8: 150,
          9: 15, 10: 11, 11: 28, 12: 145, 13: 22},
},
{
    "id": "HUM_OUT_op2_lento", "codigo": "PCT", "h": 2224, "w": 1000,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # Como PCT01K real (op2=77s — operador inexperiente a colocar perfis)
    "t": {1: 16, 2: 92, 3: 18, 4: 18, 5: 30, 6: 48, 7: 48, 8: 130,
          9: 13, 10: 9, 11: 25, 12: 18, 13: 14},
},
{
    "id": "HUM_OUT_pausa_no_op7", "codigo": "PCK", "h": 2224, "w": 950,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 70,
    # Operador parou no meio do op 7 (alinhar placa)
    "t": {1: 38, 2: 70, 3: 32, 4: 16, 5: 36, 6: 52, 7: 175, 8: 140,
          9: 22, 10: 20, 11: 25, 12: 28, 13: 24},
},
{
    "id": "HUM_OUT_dia_calmo", "codigo": "PG", "h": 2224, "w": 800,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    # Operador experiente, fim de manhã, ritmo alto. Tudo -25%.
    "t": {1: 13, 2: 22, 3: 25, 4: 9, 5: 35, 6: 22, 7: 42, 8: 95,
          9: 13, 10: 8, 11: 21, 12: 14, 13: 16},
},
{
    "id": "HUM_OUT_clinching_dificil", "codigo": "PL", "h": 2224, "w": 1100,
    "nm": 4, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    # Cravação (op 5, 11) deu problemas — perfil não alinhado
    "t": {1: 32, 2: 35, 3: 60, 4: 19, 5: 88, 6: 35, 7: 60, 8: 180,
          9: 32, 10: 25, 11: 75, 12: 30, 13: 32},
},
{
    "id": "HUM_OUT_painel_dobrado", "codigo": "PCL", "h": 2224, "w": 1000,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    # Placa veio ligeiramente empenada → ajustes muito demorados
    "t": {1: 20, 2: 42, 3: 30, 4: 14, 5: 30, 6: 70, 7: 145, 8: 220,
          9: 16, 10: 12, 11: 28, 12: 22, 13: 24},
},

# --- 36-45: variações intermédias ------------------------------------------
{
    "id": "HUM_PCL_625", "codigo": "PCL", "h": 2224, "w": 625,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 17, 2: 40, 3: 28, 4: 13, 5: 26, 6: 30, 7: 72, 8: 100,
          9: 13, 10: 6, 11: 27, 12: 26, 13: 15},
},
{
    "id": "HUM_PCL_1100", "codigo": "PCL", "h": 2224, "w": 1100,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 22, 2: 42, 3: 32, 4: 15, 5: 32, 6: 34, 7: 95, 8: 200,
          9: 17, 10: 13, 11: 29, 12: 20, 13: 30},
},
{
    "id": "HUM_PCT_900", "codigo": "PCT", "h": 2224, "w": 900,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 17, 2: 70, 3: 18, 4: 18, 5: 30, 6: 45, 7: 45, 8: 110,
          9: 12, 10: 9, 11: 24, 12: 18, 13: 13},
},
{
    "id": "HUM_PG_1100", "codigo": "PG", "h": 2224, "w": 1100,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    "t": {1: 21, 2: 35, 3: 40, 4: 14, 5: 42, 6: 35, 7: 62, 8: 175,
          9: 18, 10: 13, 11: 30, 12: 18, 13: 35},
},
{
    "id": "HUM_PS_950", "codigo": "PS", "h": 2224, "w": 950,
    "nm": 3, "nr": 3, "placas": 1, "dupla": True, "entalhes": True,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 15, 2: 35, 3: 40, 4: 38, 5: 38, 6: 35, 7: 30, 8: 145,
          9: 14, 10: 9, 11: 28, 12: 15, 13: 19},
},
{
    "id": "HUM_PL_1050", "codigo": "PL", "h": 2224, "w": 1050,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 70,
    "t": {1: 35, 2: 35, 3: 60, 4: 18, 5: 24, 6: 36, 7: 65, 8: 180,
          9: 32, 10: 32, 11: 32, 12: 30, 13: 35},
},
{
    "id": "HUM_PCK_700", "codigo": "PCK", "h": 2224, "w": 700,
    "nm": 3, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 70,
    "t": {1: 38, 2: 60, 3: 32, 4: 16, 5: 34, 6: 42, 7: 130, 8: 115,
          9: 22, 10: 18, 11: 24, 12: 26, 13: 20},
},
{
    "id": "HUM_PCK_1000", "codigo": "PCK", "h": 2224, "w": 1000,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 70,
    "t": {1: 42, 2: 72, 3: 35, 4: 17, 5: 38, 6: 55, 7: 165, 8: 155,
          9: 24, 10: 22, 11: 26, 12: 30, 13: 25},
},
{
    "id": "HUM_PG_1300", "codigo": "PG", "h": 2224, "w": 1300,
    "nm": 4, "nr": 3, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": False, "perfil_w": 46,
    "t": {1: 23, 2: 38, 3: 45, 4: 16, 5: 48, 6: 38, 7: 70, 8: 215,
          9: 20, 10: 14, 11: 32, 12: 18, 13: 38},
},
{
    "id": "HUM_PCT_1200", "codigo": "PCT", "h": 2224, "w": 1200,
    "nm": 4, "nr": 2, "placas": 1, "dupla": True, "entalhes": False,
    "zhumid": True, "perfil_w": 46,
    "t": {1: 19, 2: 75, 3: 21, 4: 21, 5: 32, 6: 52, 7: 56, 8: 160,
          9: 15, 10: 13, 11: 26, 12: 19, 13: 24},
},
]

# Sanity: 45 painéis
assert len(PANELS) == 44, f"Esperava 44 painéis, tenho {len(PANELS)}"


def _panel_to_features(p: dict) -> dict:
    """Converte template para dict de features completas (compat com pipeline)."""
    h, w = p["h"], p["w"]
    placas = p.get("placas", 1)
    dupla = p.get("dupla", True)
    perim = 2 * (h + w)
    return {
        "altura_painel_mm": int(h),
        "largura_painel_mm": int(w),
        "profundidade_painel_mm": int(p.get("perfil_w", 46)),
        "comprimento_montante_mm": int(h - 2),
        "comprimento_raia_mm": int(w - 100),
        "largura_perfil_mm": int(p.get("perfil_w", 46)),
        "espessura_perfil_mm": 0.9,
        "num_montantes": int(p["nm"]),
        "num_raias": int(p["nr"]),
        "comprimento_raia_mm_dup": int(w - 100),
        "num_furos_raia": int(p.get("furos_raia", 0)),
        "num_placas_por_face": int(placas),
        "perimetro_placa_total_mm": int(perim * placas * (2 if dupla else 1)),
        "perimetro_placa_maior_mm": int(perim),
        "espessura_placa_mm": 12.5,
        "placagem_dupla": bool(dupla),
        "tem_entalhes": bool(p.get("entalhes", False)),
        "codigo_painel": p["codigo"],
        "e_tecto": bool(p.get("tecto", False)),
        "e_pavimento": bool(p.get("pavimento", False)),
        "e_porta": bool(p.get("porta", False)),
        "e_zona_humida": bool(p.get("zhumid", False)),
    }


def _materialize(rng, n_panels: int) -> list[dict]:
    """Replica os 45 templates para chegar a n_panels observações de painel.
    Cada réplica simula UM operador a cronometrar o painel: ruído ±15% por op.
    Op 11 com t=0.001 é tratado como NaN (não dupla → não há op 11)."""
    rows = []
    per_template = max(1, n_panels // len(PANELS))
    extra = n_panels % len(PANELS)
    panel_idx = 0
    obs_id = 0
    for tmpl in PANELS:
        feats = _panel_to_features(tmpl)
        reps = per_template + (1 if panel_idx < extra else 0)
        panel_idx += 1
        for r in range(reps):
            pid = f"{tmpl['id']}_r{r}"
            for op, t_typical in tmpl["t"].items():
                if t_typical <= 0.01:
                    continue  # op não aplicável
                # Variabilidade humana: log-normal sigma=0.13 (~13%)
                t = t_typical * float(rng.lognormal(0, 0.13))
                rows.append({
                    **feats, "_panel_id": pid,
                    "micro_op_num": int(op),
                    "duration_sec": float(max(1.0, t)),
                })
            obs_id += 1
            if obs_id >= n_panels:
                return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    args = ap.parse_args()

    train_real = pd.read_parquet(OUT / "train_real.parquet")
    print(f"📥 train_real: {len(train_real)} obs, "
          f"{train_real['_panel_id'].nunique()} painéis")
    print(f"🧑‍🔧 {len(PANELS)} painéis sintéticos hand-crafted")

    for n in SIZES:
        out_path = OUT / f"dataset_human{n}.parquet"
        if out_path.exists():
            print(f"⏭  {out_path.name}")
            continue
        rng = np.random.default_rng(SEED + n)
        syn_rows = _materialize(rng, n)
        syn_df = pd.DataFrame(syn_rows)
        combined = pd.concat([train_real, syn_df], ignore_index=True)
        combined.to_parquet(out_path, index=False)
        print(f"✅ {out_path.name}  ({len(combined)} obs, "
              f"sintéticos={len(syn_df)} de {syn_df['_panel_id'].nunique()} painéis)")


if __name__ == "__main__":
    main()

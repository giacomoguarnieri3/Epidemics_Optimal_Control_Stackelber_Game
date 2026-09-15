"""Modello epidemiologico deterministico Stackelberg governo-cittadini.

Il modulo implementa la dinamica S-I-H-R-D, il comportamento dei cittadini,
l'ottimizzazione MPC del controllo pubblico e il confronto tra best response
quadratica e logaritmica. La configurazione e organizzata tramite dataclass.

Formule, parametri, flusso di esecuzione e test rapidi sono documentati in
descrizione_dettagliata_deterministic_stackelberg.txt.
"""

# =============================================================================
# 1. Import delle librerie
# =============================================================================
from dataclasses import dataclass, replace

import numpy as np
import matplotlib.pyplot as plt


@dataclass
class ParametriEpidemiologici:
    """Parametri che descrivono la dinamica epidemiologica e i ritardi."""

    N: float = 100_000
    beta: float = 0.3
    h: float = 0.04
    tau_IH: int = 8
    tau_IR: int = 13
    tau_HR: int = 10
    mu_H: float = 0.017
    tau_HD: int = 7
    considera_reinfezioni: bool = True
    tau_IRS: float = 240.0
    potenza_contatto: float = 1.0


@dataclass
class ParametriCosto:
    """Parametri usati per calcolare il costo epidemico e della policy."""

    costo_infetto_giornaliero: float = 10.0
    k_saturazione_ospedali: float = 100.0
    alpha_saturazione_ospedali: float = 6.0
    capacita_ospedaliera_infetti: float = 150.0
    cap_argomento_exp_saturazione: float = 50.0
    lambda_reg_controllo: float = 14.0
    lambda_reg_controllo_cumulato: float = 0.0


@dataclass
class ParametriComportamentali:
    """Parametri della prescrizione e della best response dei cittadini."""

    kappa_prescrizione: float = 0.05
    rho_rischio: float = 1.5
    eta_compliance: float = 12.0
    tipo_best_response: str = "quadratica"
    a_logaritmica: float = 1.5
    epsilon_logaritmica: float = 1e-3
    lambda_rischio_logaritmica: float = 4.0
    num_grid_logaritmica: int = 101
    lambda_rischio_quadratica: float = 1.0


@dataclass
class ConfigurazioneControllo:
    """Limiti e frequenza del controllo periodico del governo."""

    c_iniziale: float = 0.05
    c_min: float = 0.05
    c_max: float = 200.0
    intervallo_controllo: int = 80
    orizzonte_predizione: int = 80
    num_grid_points: int = 401
    soglia_attivazione_controllo: float = 0.005
    fattore_isteresi: float = 0.3

    # Promemoria: c_iniziale e c_min devono restare uguali nei default.


@dataclass
class StatoEpidemiologico:
    """Valori dei compartimenti in un singolo istante."""

    S: float
    I: float
    R: float
    H: float = 0.0
    D: float = 0.0


@dataclass
class RisultatoSimulazione:
    """Traiettorie e log prodotti da una simulazione completa."""

    S: np.ndarray
    I: np.ndarray
    R: np.ndarray
    H: np.ndarray
    D: np.ndarray
    c_schedule: np.ndarray
    x_bar_schedule: np.ndarray
    x_star_schedule: np.ndarray
    p_rischio_schedule: np.ndarray
    log_ottimizzazione: list[dict]

print("Librerie importate con successo.")

MAX_FLOAT = np.finfo(float).max
MAX_LOG_FLOAT = np.log(MAX_FLOAT)

# =============================================================================
# 2. Parametri del modello (stessi di deterministic.py + nuovi per Stackelberg)
# =============================================================================

# Parametro di efficacia della policy (vecchio modello, mantenuto per retro-compatibilita)
m_controllo = 2.0

# Parametri simulazione controllo periodico (MPC)
verbose_progress_default = True
mostra_grafici_default = True

# Parametri numerici
step_percent_progress_default = 5

# Profilo di esecuzione: mantiene naming esplicito e scalabile
profilo_prudente = "prudente"
profilo_target_driven = "target-driven"
profilo_esecuzione_default = profilo_prudente

# Parametri scansione calibrazione (alpha, lambda): utili per confronti di sensibilita
esegui_scansione_parametri_default = False
alpha_scan_default = [2.0, 3.0, 4.0, 5.0, 6.0]
lambda_scan_default = [20.0, 40.0, 80.0, 120.0]

# Parametri scansione calibrazione (soglia attivazione, isteresi): tarano l'ingresso/uscita del controllo
esegui_scansione_trigger_default = False
soglia_scan_default = [0.002, 0.0035, 0.005, 0.0075, 0.01]
isteresi_scan_default = [0.2, 0.3, 0.4, 0.5, 0.7]

# Parametri scansione calibrazione (kappa prescrizione, compliance, rischio): descrivono i follower
esegui_scansione_comportamento_default = False
kappa_scan_default = [0.04, 0.05, 0.06]
eta_scan_default = [10.0, 12.0, 14.0]
rho_scan_default = [1.0, 1.5, 2.0]

# Parametri scansione target picco (lambda, c_max): usati nel benchmark a due stadi
esegui_scansione_target_picco_default = False
target_picco_percent_default = 10.0
tolleranza_target_percent_default = 1.0
lambda_target_scan_default = [20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 220.0, 300.0]
c_max_target_scan_default = [20.0, 30.0, 40.0, 50.0, 65.0, 80.0]

# Parametri scansione target a due stadi: raffinamento locale dei candidati migliori
top_k_stage1_default = 3
fattori_raffinamento_lambda_default = [0.7, 0.85, 1.0, 1.15, 1.35]
fattori_raffinamento_cmax_default = [0.75, 0.9, 1.0, 1.1, 1.25]

T        = 560        # Durata della simulazione
t        = np.arange(0, T + 1)

# Calibrazione comportamentale utility logaritmica (coarse -> refine)
T_scan_calibrazione_logaritmica_default = 240
a_logaritmica_range_plausibile_default = (0.8, 2.4)
lambda_rischio_logaritmica_range_plausibile_default = (0.6, 2.0)
rho_rischio_range_plausibile_default = (0.8, 2.2)
calibrazione_logaritmica_num_punti_coarse_default = 6  # "a sestante"
calibrazione_logaritmica_num_punti_refine_default = 5
calibrazione_logaritmica_top_k_stage1_default = 4
calibrazione_logaritmica_frazione_refine_default = 0.2

parametri_epidemiologici_default = ParametriEpidemiologici()
parametri_costo_default = ParametriCosto()
parametri_comportamentali_default = ParametriComportamentali()
configurazione_controllo_default = ConfigurazioneControllo()


def crea_stato_iniziale(N=parametri_epidemiologici_default.N, I=10.0, R=0.0):
    """Costruisce lo stato iniziale garantendo S = N - I - R."""
    if N <= 0 or I < 0 or R < 0 or I + R > N:
        raise ValueError("Lo stato iniziale deve rispettare N > 0 e S >= 0.")
    return StatoEpidemiologico(S=N - I - R, I=I, R=R)


stato_iniziale_default = crea_stato_iniziale()
target_socialita_al_massimo_controllo = (
    1.0 / (1.0 + parametri_comportamentali_default.kappa_prescrizione
           * configurazione_controllo_default.c_max)
)

print(
    f"Condizioni iniziali: S_t0={stato_iniziale_default.S}, "
    f"I_t0={stato_iniziale_default.I}, R_t0={stato_iniziale_default.R}, "
    f"N={parametri_epidemiologici_default.N}"
)


def verifica_configurazione_modello():
    """Verifica i vincoli interni dei default e delle configurazioni principali."""
    parametri_epidemiologici = parametri_epidemiologici_default
    configurazione_controllo = configurazione_controllo_default

    assert parametri_epidemiologici.N > 0
    assert 0.0 <= parametri_epidemiologici.h <= 1.0
    assert 0.0 <= parametri_epidemiologici.mu_H <= 1.0
    assert parametri_epidemiologici.tau_IH >= 0
    assert parametri_epidemiologici.tau_IR >= 0
    assert parametri_epidemiologici.tau_HR >= 0
    assert parametri_epidemiologici.tau_HD >= 0
    assert parametri_epidemiologici.tau_IRS >= 0

    assert configurazione_controllo.c_min <= configurazione_controllo.c_max
    # Promemoria: nei default c_iniziale e c_min devono restare uguali.
    assert configurazione_controllo.c_iniziale == configurazione_controllo.c_min
    assert configurazione_controllo.intervallo_controllo > 0
    assert configurazione_controllo.orizzonte_predizione > 0
    assert configurazione_controllo.num_grid_points >= 1
    assert 0.0 <= configurazione_controllo.fattore_isteresi <= 1.0

    griglia_controllo = costruisci_griglia_controllo(
        configurazione_controllo.c_min,
        configurazione_controllo.c_max,
        configurazione_controllo.num_grid_points,
    )
    assert np.isclose(griglia_controllo[0], configurazione_controllo.c_min)
    assert np.isclose(griglia_controllo[-1], configurazione_controllo.c_max)

    socialita_senza_controllo = socialita_prescritta_da_governo(
        configurazione_controllo.c_min,
        parametri_comportamentali_default.kappa_prescrizione,
    )
    socialita_con_controllo = socialita_prescritta_da_governo(
        configurazione_controllo.c_max,
        parametri_comportamentali_default.kappa_prescrizione,
    )
    assert socialita_con_controllo <= socialita_senza_controllo

    assert stato_iniziale_default.S >= 0
    assert stato_iniziale_default.I >= 0
    assert stato_iniziale_default.R >= 0
    assert np.isclose(
        stato_iniziale_default.S
        + stato_iniziale_default.I
        + stato_iniziale_default.R,
        parametri_epidemiologici.N,
    )


def verifica_invarianti_simulazione(risultato, popolazione):
    """Verifica non negativita, dimensioni e conservazione della popolazione."""
    numero_giorni = len(risultato.c_schedule)
    assert risultato.S.shape == (numero_giorni + 1,)
    assert risultato.I.shape == (numero_giorni + 1,)
    assert risultato.R.shape == (numero_giorni + 1,)
    assert risultato.H.shape == (numero_giorni + 1,)
    assert risultato.D.shape == (numero_giorni + 1,)

    for compartimento in (risultato.S, risultato.I, risultato.R, risultato.H, risultato.D):
        assert np.all(np.isfinite(compartimento))
        assert np.all(compartimento >= 0.0)

    totale_iniziale = risultato.S[0] + risultato.I[0] + risultato.R[0]
    totale_finale = risultato.S[-1] + risultato.I[-1] + risultato.R[-1]
    assert np.isclose(totale_iniziale, popolazione)
    assert np.isclose(totale_finale, popolazione)


def esegui_test_modello(giorni_test=2):
    """Esegue i test rapidi del modello e restituisce il risultato di prova."""
    verifica_configurazione_modello()
    risultato = simula_sir_stackelberg_con_controllo_periodico(
        T=giorni_test,
        verbose_progress=False,
    )
    verifica_invarianti_simulazione(
        risultato,
        parametri_epidemiologici_default.N,
    )
    return risultato

# =============================================================================
# 3. Layer follower: comportamento dei cittadini
# =============================================================================
# Questo blocco contiene SOLO le funzioni che descrivono il comportamento
# microeconomico dei cittadini: prescrizione, percezione rischio, utility,
# best response e impatto della socialita sui contatti epidemiologici.

# -----------------------------------------------------------------------------
# 3A) Mappatura policy -> prescrizione e funzioni di utility
# -----------------------------------------------------------------------------

def utilita_cittadino_logaritmica(
    x_t,
    x_bar,
    p_t,
    a,
    epsilon,
    lambda_rischio,
    eta_compliance,
):
    """
    Utility del cittadino (forma logaritmica con penalty di compliance).

    U_t(x_t) = a * log(x_t + epsilon) - lambda * p_t * x_t - (eta / 2) * (x_t - x_bar)^2
    """
    x_t = np.clip(x_t, 0.0, 1.0)
    beneficio_socialita = a * np.log(x_t + epsilon)
    costo_rischio = lambda_rischio * p_t * x_t
    costo_non_conformita = 0.5 * eta_compliance * (x_t - x_bar) ** 2
    return beneficio_socialita - costo_rischio - costo_non_conformita


def socialita_prescritta_da_governo(c_s, kappa, tipo="logistica"):
    """
    Mappa/converte la spesa pubblica c_s in un livello di socialita prescritta x_bar(c_s).
    
    Parametri
    ---------
    c_s : float
        Spesa pubblica per controllo.
    kappa : float
        Parametro di sensibilita (quanto velocemente crescono le restrizioni(x_bar diminuisce) al crescere di c_s).
    tipo : str
        "logistica": x_bar = 1 / (1 + kappa * c_s)
        "esponenziale": x_bar = exp(-kappa * c_s)
    
    Ritorna
    -------
    x_bar : float in [0, 1]
        Socialita prescritta dal governo.
    """
    if tipo == "logistica":
        return 1.0 / (1.0 + kappa * max(0, c_s))
    elif tipo == "esponenziale":
        return np.exp(-kappa * max(0, c_s))
    else:
        raise ValueError(f"Tipo prescrizione non riconosciuto: {tipo}")


def rischio_percepito(I_t, N, rho_rischio=parametri_comportamentali_default.rho_rischio):
    """
    Trasforma il numero di infetti in rischio percepito dal cittadino.
    
    Parametri
    ---------
    I_t : float
        Numero di infetti al tempo t.
    N : float
        Popolazione totale.
    rho_rischio : float
        Scala di percezione (default 1.0 => rischio = I_t/N).
    
    Ritorna
    -------
    p_t : float in [0, 1]
        Rischio percepito dal cittadino.
    """
    return np.clip(rho_rischio * (I_t / N), 0.0, 1.0)


# -----------------------------------------------------------------------------
# 3B) Best response dei cittadini (per specifica di utility)
# -----------------------------------------------------------------------------
def best_response_cittadino_quadratica(
    x_bar,
    p_t,
    eta_compliance,
    lambda_rischio=parametri_comportamentali_default.lambda_rischio_quadratica,
):
    """
    Best response del cittadino per utility quadratica semplificata:

    U_t(x) = - lambda * p_t * x - (eta / 2) * (x - x_bar)^2
    => x_t^* = x_bar - (lambda * p_t) / eta, con clipping in [0, 1].

    Nota: si assume eta_compliance > 0.
    """
    if eta_compliance > 0:
        x_star_unconstrained = x_bar - (lambda_rischio * p_t) / eta_compliance
    else:
        x_star_unconstrained = x_bar
    x_star = np.clip(x_star_unconstrained, 0.0, 1.0)

    return float(x_star)


def best_response_cittadino_logaritmica(
    x_bar,
    p_t,
    a,
    epsilon,
    lambda_rischio,
    eta_compliance,
    num_grid=parametri_comportamentali_default.num_grid_logaritmica,
):
    """
    Best response del cittadino per utility logaritmica con compliance.

    Massimizza numericamente su griglia [0, 1].
    """
    griglia = np.linspace(0.0, 1.0, num_grid)
    utilita_vals = np.array([
        utilita_cittadino_logaritmica(
            x,
            x_bar,
            p_t,
            a,
            epsilon,
            lambda_rischio,
            eta_compliance,
        )
        for x in griglia
    ])
    idx_best = int(np.argmax(utilita_vals))
    return float(griglia[idx_best])


def fattore_contatto_da_socialita(x_t, potenza=parametri_epidemiologici_default.potenza_contatto):
    """
    Trasforma socialita effettiva in moltiplicatore del termine di infezione.
    
    # Opzioni:
    # - potenza=1.0 (lineare): contagio proporzionale a x_t.
    # - potenza=2.0 (convesso): contagio proporzionale a x_t^2 (matching).
    
    Parametri
    ---------
    x_t : float in [0, 1]
        Socialita effettiva.
    potenza : float
        Esponente.
    
    Ritorna
    -------
    f : float in [0, 1]
        Fattore moltiplicativo per il termine di contagio.

    # Interpretazione economica/epidemiologica
    # ----------------------------------------
    # Si usa una potenza perche la socialita non deve necessariamente tradursi in
    # contatti epidemiologici in modo lineare. La funzione f(x) = x^potenza permette
    # di scegliere una relazione flessibile:

    # - potenza = 1: relazione lineare, un raddoppio della socialita raddoppia il contatto.
    # - potenza > 1: relazione convessa, utile se i contatti crescono piu che
    #     proporzionalmente quando la socialita si concentra in reti dense o luoghi affollati.
    # - potenza < 1: relazione concava, utile se il numero di contatti cresce meno che
    #     proporzionalmente rispetto alla socialita dichiarata.

    # Nel file corrente viene usato potenza = 1.0, quindi il modello implementato e lineare.
    """
    x_t = np.clip(x_t, 0.0, 1.0)
    return float(x_t ** potenza)


# -----------------------------------------------------------------------------
# 3C) Funzioni di supporto numerico riusabili
# -----------------------------------------------------------------------------
# Queste utility sono trasversali: non definiscono comportamento economico, ma
# supportano stabilita numerica, progress logging e costruzione griglie.
# Invocata durante l'inizializzazione del modulo per configurare i flag default.
def configura_flag_scansioni(profilo_esecuzione):
    """
    Restituisce la configurazione dei flag di scansione in base al profilo.
    """
    if profilo_esecuzione == profilo_prudente:
        return {
            "esegui_scansione_parametri": False,
            "esegui_scansione_trigger": False,
            "esegui_scansione_comportamento": False,
            "esegui_scansione_target_picco": False,
        }
    if profilo_esecuzione == profilo_target_driven:
        return {
            "esegui_scansione_parametri": False,
            "esegui_scansione_trigger": False,
            "esegui_scansione_comportamento": False,
            "esegui_scansione_target_picco": True,
        }
    raise ValueError(
        f"Profilo non riconosciuto: {profilo_esecuzione}. "
        f"Usare '{profilo_prudente}' o '{profilo_target_driven}'."
    )


flag_scansioni_default = configura_flag_scansioni(profilo_esecuzione_default)
esegui_scansione_parametri_default = flag_scansioni_default["esegui_scansione_parametri"]
esegui_scansione_trigger_default = flag_scansioni_default["esegui_scansione_trigger"]
esegui_scansione_comportamento_default = flag_scansioni_default["esegui_scansione_comportamento"]
esegui_scansione_target_picco_default = flag_scansioni_default["esegui_scansione_target_picco"]


def stampa_progresso_simulazione(
    giorno_corrente,
    giorni_totali,
    label="Simulazione",
    step_percent=step_percent_progress_default,
):
    """Stampa lo stato di avanzamento a step percentuali fissi."""
    if giorni_totali <= 0:
        return

    percentuale = int(np.floor(100 * giorno_corrente / giorni_totali))
    if percentuale >= 100 or percentuale % step_percent == 0:
        print(f"[{label}] progresso: {percentuale:>3}% (giorno {giorno_corrente}/{giorni_totali})")


def somma_sicura(valori):
    """Somma valori finiti saturando al massimo rappresentabile se necessario."""
    totale = np.float64(0.0)
    for valore in valori:
        if not np.isfinite(valore):
            return MAX_FLOAT
        if totale > MAX_FLOAT - valore:
            return MAX_FLOAT
        totale += valore
    return float(totale)


def costruisci_griglia_controllo(c_min, c_max, num_punti):
    """Usa una griglia logaritmica quando i bound coprono molti ordini di grandezza."""
    if num_punti < 2:
        return np.array([float(c_min)])
    if c_max <= c_min:
        return np.array([float(c_min), float(c_max)])

    if c_min > 0.0 and (c_max / c_min) >= 100.0:
        griglia = np.geomspace(c_min, c_max, num_punti)
    else:
        griglia = np.linspace(c_min, c_max, num_punti)

    griglia[0] = c_min
    griglia[-1] = c_max
    return np.unique(griglia)


# =============================================================================
# 4. Funzioni di costo epidemiologico
# =============================================================================
# Questo blocco raccoglie il calcolo dei costi istantanei e cumulati, inclusa
# la variante con controllo variabile nel tempo.

def calcola_costo_epidemiologico_istantaneo(
    S_t,
    I_t,
    costo_infetto_giornaliero,
    k_saturazione_ospedali,
    alpha_saturazione_ospedali,
    H_t,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
):
    """Costo epidemiologico istantaneo."""
    # PROMEMORIA TESI: quando verra introdotto il compartimento decessi D,
    # aggiungere qui un termine dedicato (es. costo_decessi_giornaliero * delta_D_t)
    # nella loss istantanea, evitando doppio conteggio sui cumulati.
    _ = S_t 
    pressione_ospedaliera = H_t
    capacita_effettiva = max(float(capacita_ospedaliera_infetti), 1e-12)
    rapporto_occupazione_t = max(0.0, float(pressione_ospedaliera) / capacita_effettiva)
    arg_exp = float(np.clip(alpha_saturazione_ospedali * rapporto_occupazione_t, a_min=0.0, a_max=cap_argomento_exp_saturazione))
    return (
        costo_infetto_giornaliero * I_t
        + k_saturazione_ospedali * (np.exp(arg_exp) - 1.0)
    )


def calcola_costo_epidemiologico_cumulato(
    S,
    I,
    H,
    costo_infetto_giornaliero,
    k_saturazione_ospedali,
    alpha_saturazione_ospedali,
    t0,
    giorno_corrente,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
):
    """Costo epidemiologico cumulato tra t0 e giorno_corrente."""
    if t0 < 0 or giorno_corrente < t0:
        raise ValueError("Indici di tempo non validi.")
    if giorno_corrente >= len(S) or giorno_corrente >= len(I):
        raise ValueError("giorno_corrente eccede le traiettorie.")
    if len(H) != len(S):
        raise ValueError("La traiettoria H deve avere la stessa lunghezza di S.")

    costi_giornalieri = [
        calcola_costo_epidemiologico_istantaneo(
            S[giorno],
            I[giorno],
            costo_infetto_giornaliero,
            k_saturazione_ospedali,
            alpha_saturazione_ospedali,
            H_t=H[giorno],
            cap_argomento_exp_saturazione=cap_argomento_exp_saturazione,
            capacita_ospedaliera_infetti=capacita_ospedaliera_infetti,
        )
        for giorno in range(t0, giorno_corrente + 1)
    ]

    return somma_sicura(costi_giornalieri)


def calcola_traiettoria_costo_epidemiologico_istantaneo(
    S,
    I,
    H,
    costo_infetto_giornaliero,
    k_saturazione_ospedali,
    alpha_saturazione_ospedali,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
):
    """Ritorna il costo epidemiologico istantaneo giorno per giorno."""
    if len(S) != len(I):
        raise ValueError("Le traiettorie S e I devono avere la stessa lunghezza.")
    if len(H) != len(S):
        raise ValueError("La traiettoria H deve avere la stessa lunghezza di S e I.")

    costi = np.array([
        calcola_costo_epidemiologico_istantaneo(
            S[giorno],
            I[giorno],
            costo_infetto_giornaliero,
            k_saturazione_ospedali,
            alpha_saturazione_ospedali,
            H_t=H[giorno],
            cap_argomento_exp_saturazione=cap_argomento_exp_saturazione,
            capacita_ospedaliera_infetti=capacita_ospedaliera_infetti,
        )
        for giorno in range(len(S))
    ], dtype=float)
    return costi


def calcola_costo_epidemiologico_cumulato_con_controllo_variabile(
    S,
    I,
    H,
    costo_infetto_giornaliero,
    c_schedule,
    k_saturazione_ospedali,
    alpha_saturazione_ospedali,
    t0,
    giorno_corrente,
    lambda_reg_controllo=parametri_costo_default.lambda_reg_controllo_cumulato,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
):
    """Costo cumulato con c_s variabile nel tempo."""
    if t0 < 0 or giorno_corrente < t0:
        raise ValueError("Indici di tempo non validi.")
    if giorno_corrente >= len(S) or giorno_corrente >= len(I):
        raise ValueError("giorno_corrente eccede le traiettorie.")
    if len(c_schedule) == 0:
        raise ValueError("c_schedule non puo essere vuoto.")
    if len(H) != len(S):
        raise ValueError("La traiettoria H deve avere la stessa lunghezza di S.")

    costi_giornalieri = [
        (
            calcola_costo_epidemiologico_istantaneo(
                S[giorno],
                I[giorno],
                costo_infetto_giornaliero,
                k_saturazione_ospedali,
                alpha_saturazione_ospedali,
                H_t=H[giorno],
                cap_argomento_exp_saturazione=cap_argomento_exp_saturazione,
                capacita_ospedaliera_infetti=capacita_ospedaliera_infetti,
            )
            + lambda_reg_controllo * c_schedule[min(giorno, len(c_schedule) - 1)] ** 2
        )
        for giorno in range(t0, giorno_corrente + 1)
    ]

    return somma_sicura(costi_giornalieri)


# =============================================================================
# 5. Dinamica Stackelberg e ottimizzazione del leader
# =============================================================================
# Qui sono definite: simulazione su finestra, costo previsto su finestra,
# ottimizzazione di c_s e simulazione completa con MPC periodico.

# -----------------------------------------------------------------------------
# 5A) Simulazione e costo su finestra di predizione
# -----------------------------------------------------------------------------

def aggiorna_stato_epidemiologico(
    S_t, I_t, H_t, R_t, D_t,
    socialita_effettiva, beta, N, potenza_contatto,
    nuovi_infetti_hist, nuovi_ospedalizzati_hist, ingressi_in_R_hist,
    t_idx,
    h_eff, tau_ih_eff, tau_ir_eff, tau_hr_eff, tau_hd_eff, mu_H_eff, tau_rs_eff,
):
    """
    Calcola i flussi epidemiologici di un singolo passo temporale e restituisce
    lo stato dei compartimenti al passo successivo.

    Aggiorna in place gli array storici (nuovi_infetti_hist, nuovi_ospedalizzati_hist,
    ingressi_in_R_hist) in posizione t_idx, necessari per gestire i ritardi (tau_*).

    Ritorna
    -------
    S_next, I_next, H_next, R_next, D_next : stato al passo t_idx + 1
    """
    fattore_contatto = fattore_contatto_da_socialita(
        socialita_effettiva, potenza=potenza_contatto
    )
    nuovi_infetti = fattore_contatto * beta * S_t * I_t / N
    nuovi_infetti_hist[t_idx] = nuovi_infetti

    if t_idx >= tau_ih_eff:
        new_hospitalizations = h_eff * nuovi_infetti_hist[t_idx - tau_ih_eff]
    else:
        new_hospitalizations = 0.0
    nuovi_ospedalizzati_hist[t_idx] = new_hospitalizations

    if t_idx >= tau_ir_eff:
        new_recoveries_non_h = (1.0 - h_eff) * nuovi_infetti_hist[t_idx - tau_ir_eff]
    else:
        new_recoveries_non_h = 0.0

    if t_idx >= tau_hr_eff:
        new_recoveries_h = (1.0 - mu_H_eff) * nuovi_ospedalizzati_hist[t_idx - tau_hr_eff]
    else:
        new_recoveries_h = 0.0

    if t_idx >= tau_hd_eff:
        new_deaths_h = mu_H_eff * nuovi_ospedalizzati_hist[t_idx - tau_hd_eff]
    else:
        new_deaths_h = 0.0

    ingressi_in_R = new_recoveries_non_h + new_recoveries_h
    ingressi_in_R_hist[t_idx] = ingressi_in_R
    if tau_rs_eff >= 0 and t_idx >= tau_rs_eff:
        new_waning_immunity = ingressi_in_R_hist[t_idx - tau_rs_eff]
    else:
        new_waning_immunity = 0.0

    S_next = S_t - nuovi_infetti + new_waning_immunity
    I_next = max(0.0, I_t + nuovi_infetti - new_hospitalizations - new_recoveries_non_h)
    H_next = max(0.0, H_t + new_hospitalizations - new_recoveries_h - new_deaths_h)
    R_next = max(0.0, R_t + new_recoveries_non_h + new_recoveries_h - new_waning_immunity)
    D_next = max(0.0, D_t + new_deaths_h)

    return S_next, I_next, H_next, R_next, D_next


def simula_finestra_predizione_stackelberg(
    S_init, I_init, R_init, N, beta,
    orizzonte, c_s,
    kappa_prescrizione, rho_rischio, eta_compliance,
    a_logaritmica=parametri_comportamentali_default.a_logaritmica,
    epsilon_logaritmica=parametri_comportamentali_default.epsilon_logaritmica,
    lambda_rischio_logaritmica=parametri_comportamentali_default.lambda_rischio_logaritmica,
    num_grid_logaritmica=parametri_comportamentali_default.num_grid_logaritmica,
    h=parametri_epidemiologici_default.h,
    tau_IH=parametri_epidemiologici_default.tau_IH,
    tau_IR=parametri_epidemiologici_default.tau_IR,
    tau_HR=parametri_epidemiologici_default.tau_HR,
    mu_H=parametri_epidemiologici_default.mu_H,
    tau_HD=parametri_epidemiologici_default.tau_HD,
    H_init=stato_iniziale_default.H,
    D_init=stato_iniziale_default.D,
    tipo_best_response="quadratica",
    considera_reinfezioni=parametri_epidemiologici_default.considera_reinfezioni,
    tau_IRS=parametri_epidemiologici_default.tau_IRS,
    potenza_contatto=parametri_epidemiologici_default.potenza_contatto,
):
    """
    Simula una finestra di predizione con decisione cittadino (Stackelberg).
    
    Il governo mantiene c_s costante.
    Ogni giorno il cittadino sceglie x_t^* in risposta a I_t e c_s.
    L'infezione evolve in base a x_t^*.
    
    Parametri
    ---------
    S_init, I_init, R_init : condizioni iniziali
    N : popolazione
    beta : tasso di trasmissione
    orizzonte : lunghezza finestra
    c_s : spesa pubblica (scelta governo, costante nella finestra)
    kappa_prescrizione : sensibilita prescrizione a c_s
    rho_rischio : scala rischio percepito
    eta_compliance : parametro utility quadratica
    a_logaritmica, epsilon_logaritmica, lambda_rischio_logaritmica, num_grid_logaritmica :
        parametri utility logaritmica pura
    tipo_best_response : "quadratica" oppure "logaritmica"
    considera_reinfezioni : bool
        Se True abilita la perdita di immunita (flusso R -> S) con ritardo esplicito.
    tau_IRS : float
        Ritardo fisso (in giorni) tra ingresso in R e ritorno in S.
    
    Ritorna
    -------
    S_pred, I_pred, R_pred, H_pred, D_pred : traiettorie
    x_bar_pred, x_star_pred : prescrizione e best response
    """
    S_pred = np.zeros(orizzonte + 1)
    I_pred = np.zeros(orizzonte + 1)
    R_pred = np.zeros(orizzonte + 1)
    H_pred = np.zeros(orizzonte + 1)
    D_pred = np.zeros(orizzonte + 1)
    x_bar_pred = np.zeros(orizzonte + 1)
    x_star_pred = np.zeros(orizzonte + 1)
    nuovi_infetti_hist = np.zeros(orizzonte)
    nuovi_ospedalizzati_hist = np.zeros(orizzonte)
    ingressi_in_R_hist = np.zeros(orizzonte)
    
    S_pred[0] = S_init
    I_pred[0] = I_init
    R_pred[0] = R_init
    H_pred[0] = max(0.0, float(H_init))
    D_pred[0] = max(0.0, float(D_init))

    h_eff = float(np.clip(h, 0.0, 1.0))
    tau_ih_eff = int(max(0, tau_IH))
    tau_ir_eff = int(max(0, tau_IR))
    tau_hr_eff = int(max(0, tau_HR))
    tau_hd_eff = int(max(0, tau_HD))
    mu_H_eff = float(np.clip(mu_H, 0.0, 1.0))
    if considera_reinfezioni and tau_IRS > 0.0:
        tau_rs_eff = int(max(0, round(tau_IRS)))
    else:
        tau_rs_eff = -1

    socialita_prescritta = socialita_prescritta_da_governo(
        c_s, kappa_prescrizione, tipo="logistica"
    )
    x_bar_pred[0] = socialita_prescritta
    
    for k in range(orizzonte):
        rischio_percepito_corrente = rischio_percepito(
            I_pred[k] + H_pred[k], N, rho_rischio
        )

        if tipo_best_response == "quadratica":
            socialita_effettiva = best_response_cittadino_quadratica(
                socialita_prescritta,
                rischio_percepito_corrente,
                eta_compliance,
            )
        elif tipo_best_response == "logaritmica":
            socialita_effettiva = best_response_cittadino_logaritmica(
                socialita_prescritta,
                rischio_percepito_corrente,
                a_logaritmica,
                epsilon_logaritmica,
                lambda_rischio_logaritmica,
                eta_compliance,
                num_grid=num_grid_logaritmica,
            )
        else:
            raise ValueError(f"tipo_best_response non supportato: {tipo_best_response}")
        
        x_star_pred[k] = socialita_effettiva

        S_pred[k + 1], I_pred[k + 1], H_pred[k + 1], R_pred[k + 1], D_pred[k + 1] = aggiorna_stato_epidemiologico(
            S_pred[k], I_pred[k], H_pred[k], R_pred[k], D_pred[k],
            socialita_effettiva, beta, N, potenza_contatto,
            nuovi_infetti_hist, nuovi_ospedalizzati_hist, ingressi_in_R_hist,
            k,
            h_eff, tau_ih_eff, tau_ir_eff, tau_hr_eff, tau_hd_eff, mu_H_eff, tau_rs_eff,
        )
        
        x_bar_pred[k + 1] = socialita_prescritta
        x_star_pred[k + 1] = socialita_effettiva
    
    return S_pred, I_pred, R_pred, H_pred, D_pred, x_bar_pred, x_star_pred


def costo_previsto_su_finestra_stackelberg(
    S_init, I_init, R_init, N, beta,
    orizzonte, costo_infetto_giornaliero,
    k_saturazione_ospedali, alpha_saturazione_ospedali,
    c_s, kappa_prescrizione,
    rho_rischio,
    eta_compliance,
    a_logaritmica=parametri_comportamentali_default.a_logaritmica,
    epsilon_logaritmica=parametri_comportamentali_default.epsilon_logaritmica,
    lambda_rischio_logaritmica=parametri_comportamentali_default.lambda_rischio_logaritmica,
    num_grid_logaritmica=parametri_comportamentali_default.num_grid_logaritmica,
    h=parametri_epidemiologici_default.h,
    tau_IH=parametri_epidemiologici_default.tau_IH,
    tau_IR=parametri_epidemiologici_default.tau_IR,
    tau_HR=parametri_epidemiologici_default.tau_HR,
    mu_H=parametri_epidemiologici_default.mu_H,
    tau_HD=parametri_epidemiologici_default.tau_HD,
    H_init=stato_iniziale_default.H,
    D_init=stato_iniziale_default.D,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
    lambda_reg_controllo=parametri_costo_default.lambda_reg_controllo,
    tipo_best_response="quadratica",
    considera_reinfezioni=parametri_epidemiologici_default.considera_reinfezioni,
    tau_IRS=parametri_epidemiologici_default.tau_IRS,
    potenza_contatto=parametri_epidemiologici_default.potenza_contatto,
):
    """
    Calcola il costo previsto su una finestra considerando la best response cittadino.

    Il costo totale e dato da due componenti:

        J(c_s) = J_epidemico(c_s) + J_controllo(c_s)

    dove:

        J_epidemico(c_s) = somma dei costi di stato lungo la traiettoria predetta
        J_controllo(c_s) = lambda_reg_controllo * c_s^2 * (orizzonte + 1)

    Nella versione corrente, c_s entra nel costo di stato in modo indiretto,
    perche cambia la traiettoria di I_t tramite la catena:

        c_s -> x_bar(c_s) -> x_t^* -> new_infections -> I_t
    """
    S_pred, I_pred, _, H_pred, _, _, _ = simula_finestra_predizione_stackelberg(
        S_init, I_init, R_init, N, beta,
        orizzonte, c_s,
        kappa_prescrizione,
        rho_rischio, eta_compliance,
        a_logaritmica, epsilon_logaritmica, lambda_rischio_logaritmica,
        num_grid_logaritmica,
        h,
        tau_IH,
        tau_IR,
        tau_HR,
        mu_H,
        tau_HD,
        H_init,
        D_init,
        tipo_best_response,
        considera_reinfezioni,
        tau_IRS,
        potenza_contatto,
    )
    
    costo_epidemico = calcola_costo_epidemiologico_cumulato(
        S_pred, I_pred, H_pred,
        costo_infetto_giornaliero, k_saturazione_ospedali, alpha_saturazione_ospedali,
        t0=0, giorno_corrente=orizzonte,
        cap_argomento_exp_saturazione=cap_argomento_exp_saturazione,
        capacita_ospedaliera_infetti=capacita_ospedaliera_infetti,
    )
    
    costo_controllo = lambda_reg_controllo * c_s ** 2 * (orizzonte + 1)
    return costo_epidemico + costo_controllo


def ottimizza_c_s_su_finestra_stackelberg(
    S_init, I_init, R_init, N, beta,
    orizzonte, costo_infetto_giornaliero, k_saturazione_ospedali, alpha_saturazione_ospedali,
    c_iniziale, c_min, c_max,
    kappa_prescrizione, rho_rischio,
    eta_compliance,
    a_logaritmica=parametri_comportamentali_default.a_logaritmica,
    epsilon_logaritmica=parametri_comportamentali_default.epsilon_logaritmica,
    lambda_rischio_logaritmica=parametri_comportamentali_default.lambda_rischio_logaritmica,
    num_grid_logaritmica=parametri_comportamentali_default.num_grid_logaritmica,
    h=parametri_epidemiologici_default.h,
    tau_IH=parametri_epidemiologici_default.tau_IH,
    tau_IR=parametri_epidemiologici_default.tau_IR,
    tau_HR=parametri_epidemiologici_default.tau_HR,
    mu_H=parametri_epidemiologici_default.mu_H,
    tau_HD=parametri_epidemiologici_default.tau_HD,
    H_init=stato_iniziale_default.H,
    D_init=stato_iniziale_default.D,
    cap_argomento_exp_saturazione=parametri_costo_default.cap_argomento_exp_saturazione,
    capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
    lambda_reg_controllo=parametri_costo_default.lambda_reg_controllo,
    tipo_best_response="quadratica",
    considera_reinfezioni=parametri_epidemiologici_default.considera_reinfezioni,
    tau_IRS=parametri_epidemiologici_default.tau_IRS,
    potenza_contatto=parametri_epidemiologici_default.potenza_contatto,
    num_grid_points=configurazione_controllo_default.num_grid_points,
):
    """
    Ottimizza c_s su una finestra con grid search, considerando la reazione cittadino.

    Per ogni candidato c_s nella griglia [c_min, c_max], il governo:
    1. traduce c_s in prescrizione x_bar(c_s);
    2. simula la traiettoria epidemiologica prevista sulla finestra;
    3. calcola il costo totale J(c_s);
    4. sceglie il c_s che minimizza J.

    Questo e un problema di Stackelberg perche il leader (governo) anticipa la
    best response del follower (cittadini) invece di trattare la socialita come esogena.
    """
    c_iniziale_clip = float(np.clip(c_iniziale, c_min, c_max))
    J_iniziale = costo_previsto_su_finestra_stackelberg(
        S_init, I_init, R_init, N, beta, orizzonte,
        costo_infetto_giornaliero, k_saturazione_ospedali, alpha_saturazione_ospedali,
        c_iniziale_clip, kappa_prescrizione, rho_rischio,
        eta_compliance, a_logaritmica, epsilon_logaritmica, lambda_rischio_logaritmica, num_grid_logaritmica,
        h, tau_IH, tau_IR, tau_HR,
        mu_H, tau_HD,
        H_init, D_init, cap_argomento_exp_saturazione,
        capacita_ospedaliera_infetti, lambda_reg_controllo,
        tipo_best_response,
        considera_reinfezioni,
        tau_IRS,
        potenza_contatto,
    )
    
    griglia_c = costruisci_griglia_controllo(c_min, c_max, num_grid_points)
    valori_J = np.array([
        costo_previsto_su_finestra_stackelberg(
            S_init, I_init, R_init, N, beta, orizzonte,
            costo_infetto_giornaliero, k_saturazione_ospedali, alpha_saturazione_ospedali,
            c_val, kappa_prescrizione, rho_rischio,
            eta_compliance, 
            a_logaritmica, epsilon_logaritmica, lambda_rischio_logaritmica,
            num_grid_logaritmica,
            h,
            tau_IH,
            tau_IR,
            tau_HR,
            mu_H,
            tau_HD,
            H_init,
            D_init,
            cap_argomento_exp_saturazione,
            capacita_ospedaliera_infetti,
            lambda_reg_controllo,
            tipo_best_response,
            considera_reinfezioni,
            tau_IRS,
            potenza_contatto,
        )
        for c_val in griglia_c
    ])
    
    mask_finiti = np.isfinite(valori_J)
    if not np.any(mask_finiti):
        c_corrente = c_iniziale_clip
        J_corrente = J_iniziale
        stop_reason = "all_nan"
        iter_done = 1
    else:
        idx_validi = np.where(mask_finiti)[0]
        idx_best_rel = int(np.argmin(valori_J[idx_validi]))
        idx_best = int(idx_validi[idx_best_rel])
        c_corrente = float(griglia_c[idx_best])
        J_corrente = float(valori_J[idx_best])
        stop_reason = "grid_search"
        iter_done = len(idx_validi)
    
    if np.isfinite(J_corrente) and np.isfinite(J_iniziale):
        last_delta_costo_assoluto = abs(J_corrente - J_iniziale)
        last_delta_costo_relativo = last_delta_costo_assoluto / (abs(J_iniziale) + 1e-12)
    else:
        last_delta_costo_assoluto = np.inf
        last_delta_costo_relativo = np.inf
    
    info = {
        "iterations": iter_done,
        "stop_reason": stop_reason,
        "last_delta_costo_assoluto": float(last_delta_costo_assoluto),
        "last_delta_costo_relativo": float(last_delta_costo_relativo),
        "c_ottimo": float(c_corrente),
        "J_ottimo": float(J_corrente),
    }
    return c_corrente, info


# -----------------------------------------------------------------------------
# 5B) Simulazione completa con controllo periodico (MPC)
# -----------------------------------------------------------------------------
def _simula_sir_stackelberg_con_parametri(
    stato_iniziale,
    parametri_epidemiologici,
    parametri_costo,
    parametri_comportamentali,
    configurazione_controllo,
    T,
    verbose_progress=verbose_progress_default,
):
    """
    Simula il modello Stackelberg con MPC governo e best response cittadino periodico.
    
    Regola operativa:
    1) Governo decide c_s periodicamente (MPC).
    2) Cittadini osservano c_s e lo stato I_t, scelgono x_t^*.
    3) Dinamica evolve in base a x_t^*.

    Se considera_reinfezioni=True, il modello passa a una dinamica SIRS con
    flusso R -> S parametrizzato da tau_IRS.
    """
    S_t0, I_t0, R_t0 = stato_iniziale.S, stato_iniziale.I, stato_iniziale.R
    H_init, D_init = stato_iniziale.H, stato_iniziale.D

    N = parametri_epidemiologici.N
    beta = parametri_epidemiologici.beta
    h = parametri_epidemiologici.h
    tau_IH = parametri_epidemiologici.tau_IH
    tau_IR = parametri_epidemiologici.tau_IR
    tau_HR = parametri_epidemiologici.tau_HR
    mu_H = parametri_epidemiologici.mu_H
    tau_HD = parametri_epidemiologici.tau_HD
    considera_reinfezioni = parametri_epidemiologici.considera_reinfezioni
    tau_IRS = parametri_epidemiologici.tau_IRS
    potenza_contatto = parametri_epidemiologici.potenza_contatto

    costo_infetto_giornaliero = parametri_costo.costo_infetto_giornaliero
    k_saturazione_ospedali = parametri_costo.k_saturazione_ospedali
    alpha_saturazione_ospedali = parametri_costo.alpha_saturazione_ospedali
    cap_argomento_exp_saturazione = parametri_costo.cap_argomento_exp_saturazione
    capacita_ospedaliera_infetti = parametri_costo.capacita_ospedaliera_infetti
    lambda_reg_controllo = parametri_costo.lambda_reg_controllo

    c_iniziale = configurazione_controllo.c_iniziale
    intervallo_controllo = configurazione_controllo.intervallo_controllo
    orizzonte_predizione = configurazione_controllo.orizzonte_predizione
    c_min = configurazione_controllo.c_min
    c_max = configurazione_controllo.c_max
    soglia_attivazione_controllo = configurazione_controllo.soglia_attivazione_controllo
    fattore_isteresi = configurazione_controllo.fattore_isteresi
    num_grid_points = configurazione_controllo.num_grid_points

    kappa_prescrizione = parametri_comportamentali.kappa_prescrizione
    rho_rischio = parametri_comportamentali.rho_rischio
    eta_compliance = parametri_comportamentali.eta_compliance
    a_logaritmica = parametri_comportamentali.a_logaritmica
    epsilon_logaritmica = parametri_comportamentali.epsilon_logaritmica
    lambda_rischio_logaritmica = parametri_comportamentali.lambda_rischio_logaritmica
    num_grid_logaritmica = parametri_comportamentali.num_grid_logaritmica
    tipo_best_response = parametri_comportamentali.tipo_best_response

    S = np.zeros(T + 1)
    I = np.zeros(T + 1)
    R = np.zeros(T + 1)
    H = np.zeros(T + 1)
    D = np.zeros(T + 1)
    nuovi_infetti_hist = np.zeros(T)
    nuovi_ospedalizzati_hist = np.zeros(T)
    ingressi_in_R_hist = np.zeros(T)
    S[0], I[0], R[0] = S_t0, I_t0, R_t0
    H[0] = max(0.0, float(H_init))
    D[0] = max(0.0, float(D_init))
    
    c_schedule = np.zeros(T)
    x_bar_schedule = np.zeros(T)
    x_star_schedule = np.zeros(T)
    p_rischio_schedule = np.zeros(T)
    log_ottimizzazione = []
    
    giorno = 0
    c_guess = float(np.clip(c_iniziale, c_min, c_max))
    ultimo_checkpoint_stampato = -1                             # Per evitare di stampare troppo spesso, usiamo un checkpoint basato su percentuale di completamento.
    controllo_attivo = False                                    # Stato del controllo (attivo o no) basato sulla soglia di infetti.
    prossimo_giorno_ottimizzazione = None                       # Giorno in cui il governo eseguira la prossima ottimizzazione (se controllo attivo).
    c_applicato = c_min                                         # c_s effettivamente applicato oggi (inizialmente nessun controllo).  
    soglia_infetti_assoluta = soglia_attivazione_controllo * N  # Soglia in termini di numero assoluto di infetti per attivare il controllo.
    soglia_bassa = soglia_infetti_assoluta * fattore_isteresi   # Soglia bassa per disattivare il controllo, creando un'isteresi per evitare on-off frequenti.
    h_eff = float(np.clip(h, 0.0, 1.0))        # Efficienza ospedalizzazione, clippata per stabilita numerica.
    tau_ih_eff = int(max(0, tau_IH))               # Ritardo tra infezione e ospedalizzazione.
    tau_ir_eff = int(max(0, tau_IR))   # Ritardo guarigione non ospedalizzati.
    tau_hr_eff = int(max(0, tau_HR))       # Ritardo guarigione ospedalizzati.
    tau_hd_eff = int(max(0, tau_HD))            # Ritardo decesso ospedalizzati.
    mu_H_eff = float(np.clip(mu_H, 0.0, 1.0))  # Quota decessi tra ospedalizzati.
    if considera_reinfezioni and tau_IRS > 0.0:
        tau_rs_eff = int(max(0, round(tau_IRS)))
    else:
        tau_rs_eff = -1

    if tipo_best_response not in ("quadratica", "logaritmica"): 
        raise ValueError(
            "tipo_best_response deve essere 'quadratica' oppure 'logaritmica'."
        )
    
    if verbose_progress:
        print("\n[Stackelberg MPC] avvio simulazione...")
        stampa_progresso_simulazione(0, T, label="Stackelberg MPC")
    
    while giorno < T:
        # Attivazione/disattivazione controllo su soglia infetti
        infetti_attivi = I[giorno] + H[giorno]
        if (not controllo_attivo) and (infetti_attivi >= soglia_infetti_assoluta): 
            controllo_attivo = True
            prossimo_giorno_ottimizzazione = giorno #
        
        if controllo_attivo and (infetti_attivi < soglia_bassa): 
            controllo_attivo = False
            prossimo_giorno_ottimizzazione = None
            c_applicato = c_min
        
        # Ottimizzazione periodica del governo
        if controllo_attivo and (prossimo_giorno_ottimizzazione is not None) and (giorno >= prossimo_giorno_ottimizzazione): 
            orizzonte_ottimizzazione = min(orizzonte_predizione, T - giorno)
            
            # !!!Ottimizza c_s sulla finestra di predizione considerando la best response dei cittadini
            c_ottimo, info = ottimizza_c_s_su_finestra_stackelberg(
                S[giorno], I[giorno],  R[giorno], N, beta,
                orizzonte_ottimizzazione, costo_infetto_giornaliero,
                k_saturazione_ospedali, alpha_saturazione_ospedali,
                c_guess, c_min, c_max,
                kappa_prescrizione, rho_rischio, eta_compliance,
                a_logaritmica, epsilon_logaritmica, lambda_rischio_logaritmica,
                num_grid_logaritmica,
                h_eff, tau_ih_eff, tau_ir_eff, tau_hr_eff, mu_H_eff, tau_hd_eff,
                H[giorno], D[giorno],
                cap_argomento_exp_saturazione,
                capacita_ospedaliera_infetti,
                lambda_reg_controllo,
                tipo_best_response,
                considera_reinfezioni,
                tau_IRS,
                potenza_contatto,
                num_grid_points,
            )
            
            c_applicato = c_ottimo
            info["giorno_start"] = int(giorno)
            info["giorno_end"] = int(min(giorno + intervallo_controllo, T))
            info["orizzonte_predizione"] = int(orizzonte_ottimizzazione)
            log_ottimizzazione.append(info)
            
            c_guess = c_ottimo
            prossimo_giorno_ottimizzazione = giorno + intervallo_controllo
        elif not controllo_attivo:
            c_applicato = c_min
        
        # Decisione cittadino e evoluzione dinamica
        socialita_prescritta = socialita_prescritta_da_governo(
            c_applicato, kappa_prescrizione, tipo="logistica"
        )
        rischio_percepito_corrente = rischio_percepito(
            infetti_attivi, N, rho_rischio
        )

        if tipo_best_response == "quadratica":
            socialita_effettiva = best_response_cittadino_quadratica(
                socialita_prescritta,
                rischio_percepito_corrente,
                eta_compliance,
            )
        else:
            socialita_effettiva = best_response_cittadino_logaritmica(
                socialita_prescritta,
                rischio_percepito_corrente,
                a_logaritmica,
                epsilon_logaritmica,
                lambda_rischio_logaritmica,
                eta_compliance,
                num_grid=num_grid_logaritmica,
            )
        # La socialita effettiva influenza i nuovi infetti tramite il fattore di contatto.
        S[giorno + 1], I[giorno + 1], H[giorno + 1], R[giorno + 1], D[giorno + 1] = aggiorna_stato_epidemiologico(
            S[giorno], I[giorno], H[giorno], R[giorno], D[giorno],
            socialita_effettiva, beta, N, potenza_contatto,
            nuovi_infetti_hist, nuovi_ospedalizzati_hist, ingressi_in_R_hist,
            giorno,
            h_eff, tau_ih_eff, tau_ir_eff, tau_hr_eff, tau_hd_eff, mu_H_eff, tau_rs_eff,
        )
        
        c_schedule[giorno] = c_applicato
        x_bar_schedule[giorno] = socialita_prescritta
        x_star_schedule[giorno] = socialita_effettiva
        p_rischio_schedule[giorno] = rischio_percepito_corrente
        
        if verbose_progress:
            percentuale = int(np.floor(100 * (giorno + 1) / T))
            checkpoint = percentuale // 5
            if checkpoint > ultimo_checkpoint_stampato:
                ultimo_checkpoint_stampato = checkpoint
                stampa_progresso_simulazione(giorno + 1, T, label="Stackelberg MPC")
        
        giorno += 1
    
    if verbose_progress:
        print("[Stackelberg MPC] simulazione completata.")
    return RisultatoSimulazione(
        S=S,
        I=I,
        R=R,
        H=H,
        D=D,
        c_schedule=c_schedule,
        x_bar_schedule=x_bar_schedule,
        x_star_schedule=x_star_schedule,
        p_rischio_schedule=p_rischio_schedule,
        log_ottimizzazione=log_ottimizzazione,
    )


def simula_sir_stackelberg_con_controllo_periodico(
    T,
    stato_iniziale=stato_iniziale_default,
    parametri_epidemiologici=parametri_epidemiologici_default,
    parametri_costo=parametri_costo_default,
    parametri_comportamentali=parametri_comportamentali_default,
    configurazione_controllo=configurazione_controllo_default,
    verbose_progress=verbose_progress_default,
):
    """Esegue una simulazione MPC usando la configurazione del modello."""
    return _simula_sir_stackelberg_con_parametri(
        stato_iniziale=stato_iniziale,
        parametri_epidemiologici=parametri_epidemiologici,
        parametri_costo=parametri_costo,
        parametri_comportamentali=parametri_comportamentali,
        configurazione_controllo=configurazione_controllo,
        T=T,
        verbose_progress=verbose_progress,
    )


# =============================================================================
# 6. Analisi output: grafici e scansioni di calibrazione
# =============================================================================
# Questo blocco e dedicato a funzioni di post-analisi: plotting e benchmark.

# -----------------------------------------------------------------------------
# 6A) Funzioni di visualizzazione
# -----------------------------------------------------------------------------

def plot_dinamica_compartimenti_stackelberg(
    t, S, I, R, parametri_epidemiologici, t_picco,
    H=None,
    D=None,
    simulation_label="quadratica",
    output_path="sir_compartimenti_stackelberg.png",
):
    """Visualizza dinamica compartimenti (stessa logica di deterministic.py)."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    fig.suptitle(
        f"Modello SIR Stackelberg - Governo vs Cittadini\n"
        f"Utility cittadini: {simulation_label}  |  "
        f"$N={parametri_epidemiologici.N}$,  "
        f"$\\beta={parametri_epidemiologici.beta}$",
        fontsize=14,
        fontweight="bold",
    )
    
    ax1 = axes[0]
    ax1.plot(t, S / parametri_epidemiologici.N * 100, color="steelblue", lw=2, label="S - Suscettibili")
    ax1.plot(t, I / parametri_epidemiologici.N * 100, color="crimson", lw=2, label="I - Infetti (con Stackelberg)")
    ax1.plot(t, R / parametri_epidemiologici.N * 100, color="forestgreen", lw=2, label="R - Rimossi/Guariti")
    if H is not None:
        ax1.plot(t, H / parametri_epidemiologici.N * 100, color="darkorange", lw=2, label="H - Ospedalizzati")
    if D is not None:
        ax1.plot(t, D / parametri_epidemiologici.N * 100, color="black", lw=2, label="D - Decessi cumulati")
    ax1.axvline(t_picco, color="crimson", lw=1.2, ls="--", alpha=0.6,
                label=f"Picco I (giorno {t_picco})")
    ax1.set_ylabel("Frazione di popolazione (%)", fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Evoluzione dei compartimenti nel tempo", fontsize=11)
    
    ax2 = axes[1]
    # Incidenza realizzata coerente con la dinamica simulata.
    nuovi_infetti = np.maximum(0.0, S[:-1] - S[1:])
    ax2.plot(t[:-1], nuovi_infetti, color="crimson", lw=2,
             label="Nuovi infetti / giorno")
    ax2.set_ylabel("Nuovi infetti", fontsize=11, color="crimson")
    ax2.tick_params(axis="y", colors="crimson")
    ax2.spines["left"].set_color("crimson")

    ax2_right = None
    ax2_deaths = None
    if H is not None:
        ax2_right = ax2.twinx()
        ax2_right.plot(t, H, color="darkorange", lw=2.0, alpha=0.95, label="Ospedalizzati H(t)")
        ax2_right.set_ylabel("Ospedalizzati", fontsize=11, color="darkorange")
        ax2_right.tick_params(axis="y", labelcolor="darkorange", colors="darkorange")
        ax2_right.spines["right"].set_color("darkorange")
        ax2_right.patch.set_visible(False)
        ax2_right.set_zorder(3)

    if D is not None:
        nuovi_decessi = np.maximum(0.0, D[1:] - D[:-1])
        scala_decessi = 1.2
        if ax2_right is not None:
            ax2_deaths = ax2.twinx()
            ax2_deaths.spines["right"].set_position(("outward", 55))
        else:
            ax2_deaths = ax2.twinx()
        ax2_deaths.patch.set_visible(False)
        ax2_deaths.set_zorder(4)
        ax2_deaths.plot(
            t[:-1],
            nuovi_decessi * scala_decessi,
            color="black",
            lw=1.4,
            alpha=0.75,
            ls="--",
            label="Nuovi decessi / giorno",
        )
        ax2_deaths.set_ylabel("Nuovi decessi (scala 1.2x)", fontsize=11, color="black")
        ax2_deaths.tick_params(axis="y", labelcolor="black", colors="black")
        ax2_deaths.spines["right"].set_color("black")

        # Ridisegna H sopra la curva dei decessi per evitare sovrapposizione visiva.
        if ax2_right is not None:
            ax2_right.plot(
                t,
                H,
                color="darkorange",
                lw=2.4,
                alpha=1.0,
                label="_nolegend_",
                zorder=10,
            )

    if ax2_right is not None or ax2_deaths is not None:
        lines_left, labels_left = ax2.get_legend_handles_labels()
        lines_right, labels_right = [], []
        if ax2_right is not None:
            lr, lb = ax2_right.get_legend_handles_labels()
            lines_right.extend(lr)
            labels_right.extend(lb)
        if ax2_deaths is not None:
            lr, lb = ax2_deaths.get_legend_handles_labels()
            lines_right.extend(lr)
            labels_right.extend(lb)
        ax2.legend(lines_left + lines_right, labels_left + labels_right, fontsize=10, loc="upper right")
    else:
        ax2.legend(fontsize=10)
    ax2.set_xlabel("Tempo (giorni)", fontsize=11)
    ax2.set_title("Incidenza giornaliera (flusso S -> I)", fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


def plot_controllo_e_comportamento_stackelberg(
    t, S, I, c_schedule, x_bar_schedule, x_star_schedule, p_rischio_schedule,
    H,
    parametri_costo,
    simulation_label="quadratica",
    output_path="sir_stackelberg_analisi.png",
):
    """Visualizza c_s, prescrizione e best response nel tempo."""
    t_controllo = t[:-1]

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)

    costo_istantaneo = calcola_traiettoria_costo_epidemiologico_istantaneo(
        S,
        I,
        H,
        parametri_costo.costo_infetto_giornaliero,
        parametri_costo.k_saturazione_ospedali,
        parametri_costo.alpha_saturazione_ospedali,
        capacita_ospedaliera_infetti=parametri_costo.capacita_ospedaliera_infetti,
    )
    costo_istantaneo_controllo = costo_istantaneo[:-1]
    
    # c_s(t)
    axes[0].step(t_controllo, c_schedule, where="post", lw=2, color="purple", label="c_s(t) - Governo")
    axes[0].set_ylabel("c_s", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    ax0_right = axes[0].twinx()
    ax0_right.plot(
        t_controllo,
        costo_istantaneo_controllo,
        lw=2,
        color="black",
        alpha=0.85,
        label="Costo epidemico istantaneo",
    )
    ax0_right.set_ylabel("Costo epidemico", fontsize=10, color="black")
    ax0_right.tick_params(axis="y", labelcolor="black")
    lines_left, labels_left = axes[0].get_legend_handles_labels()
    lines_right, labels_right = ax0_right.get_legend_handles_labels()
    axes[0].legend(lines_left + lines_right, labels_left + labels_right, fontsize=9)
    axes[0].set_title("Spesa pubblica e costo epidemico istantaneo", fontsize=11)
    
    # x_bar vs x_star
    axes[1].plot(t_controllo, x_bar_schedule, lw=2, color="orange", label="$\\bar{x}(t)$ - Prescrizione", marker='o', markersize=2)
    axes[1].plot(t_controllo, x_star_schedule, lw=2, color="green", label="$x^*(t)$ - Best response", marker='s', markersize=2)
    axes[1].set_ylabel("Socialita", fontsize=10)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)
    axes[1].set_title("Prescrizione vs comportamento cittadini", fontsize=11)
    
    # Compliance gap
    compliance_gap = x_star_schedule - x_bar_schedule
    axes[2].bar(t_controllo, compliance_gap, color=['green' if gap >= 0 else 'red' for gap in compliance_gap],
                alpha=0.6, width=1, label="Compliance gap ($x^* - \\bar{x}$)")
    axes[2].axhline(0, color='black', lw=0.5)
    axes[2].set_ylabel("Gap", fontsize=10)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=9)
    axes[2].set_title("Scostamento dalla prescrizione", fontsize=11)
    
    # Rischio percepito
    axes[3].plot(t_controllo, p_rischio_schedule, lw=2, color="darkred", label="$p_t$ - Rischio percepito")
    axes[3].fill_between(t_controllo, 0, p_rischio_schedule, alpha=0.3, color="darkred")
    axes[3].set_ylabel("Rischio", fontsize=10)
    axes[3].set_ylim(0, 1.05)
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(fontsize=9)
    axes[3].set_title("Rischio epidemico percepito", fontsize=11)

    axes[3].set_xlabel("Tempo (giorni)", fontsize=11)
    
    fig.suptitle(
        f"Analisi Stackelberg ({simulation_label}): Policy governo vs Comportamento cittadini",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


# =============================================================================
# 7. Script di esecuzione (entrypoint)
# =============================================================================
# Blocco eseguibile: imposta i parametri di run, lancia le simulazioni di
# confronto e salva gli output grafici.

def main():
    print("\n" + "=" * 80)
    print("SIMULAZIONE STACKELBERG (Governo vs Cittadini)")
    print("=" * 80)
    print(
        "Reinfezioni abilitate: "
        f"{parametri_epidemiologici_default.considera_reinfezioni} | "
        f"ritardo immunita R->S (giorni): "
        f"{parametri_epidemiologici_default.tau_IRS:.1f}"
    )

    risultati_confronto = esegui_confronto_quadratica_vs_logaritmica()
    genera_grafici_confronto(risultati_confronto)

    if mostra_grafici_default:
        plt.show()
    else:
        plt.close('all')


def esegui_confronto_quadratica_vs_logaritmica():
    """
    Esegue le due simulazioni, calcola metriche comparative e stampa il report.
    """
    a_logaritmica_calibrata = parametri_comportamentali_default.a_logaritmica
    lambda_rischio_logaritmica_calibrata = parametri_comportamentali_default.lambda_rischio_logaritmica
    rho_rischio_logaritmica_calibrato = parametri_comportamentali_default.rho_rischio

    print("\n" + "=" * 80)
    print("CONFRONTO FINALE IN SINGOLA RUN: QUADRATICA VS LOGARITMICA")
    print("=" * 80)

    risultato_quadratico = simula_sir_stackelberg_con_controllo_periodico(
        T=T,
        stato_iniziale=stato_iniziale_default,
        parametri_epidemiologici=parametri_epidemiologici_default,
        parametri_costo=parametri_costo_default,
        parametri_comportamentali=replace(
            parametri_comportamentali_default,
            tipo_best_response="quadratica",
        ),
        configurazione_controllo=configurazione_controllo_default,
        verbose_progress=verbose_progress_default,
    )

    risultato_logaritmico = simula_sir_stackelberg_con_controllo_periodico(
        T=T,
        stato_iniziale=stato_iniziale_default,
        parametri_epidemiologici=parametri_epidemiologici_default,
        parametri_costo=parametri_costo_default,
        parametri_comportamentali=replace(
            parametri_comportamentali_default,
            tipo_best_response="logaritmica",
            rho_rischio=parametri_comportamentali_default.rho_rischio,
        ),
        configurazione_controllo=configurazione_controllo_default,
        verbose_progress=verbose_progress_default,
    )

    giorno_picco_quadratica = int(risultato_quadratico.I.argmax())
    giorno_picco_logaritmica = int(risultato_logaritmico.I.argmax())
    picco_infetti_quadratica = float(risultato_quadratico.I.max())
    picco_infetti_logaritmica = float(risultato_logaritmico.I.max())

    costo_totale_quadratica = calcola_costo_epidemiologico_cumulato_con_controllo_variabile(
        risultato_quadratico.S, risultato_quadratico.I, risultato_quadratico.H,
        parametri_costo_default.costo_infetto_giornaliero,
        risultato_quadratico.c_schedule,
        parametri_costo_default.k_saturazione_ospedali,
        parametri_costo_default.alpha_saturazione_ospedali,
        0, T, parametri_costo_default.lambda_reg_controllo,
        capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
    )
    costo_totale_logaritmica = calcola_costo_epidemiologico_cumulato_con_controllo_variabile(
        risultato_logaritmico.S, risultato_logaritmico.I, risultato_logaritmico.H,
        parametri_costo_default.costo_infetto_giornaliero,
        risultato_logaritmico.c_schedule,
        parametri_costo_default.k_saturazione_ospedali,
        parametri_costo_default.alpha_saturazione_ospedali,
        0, T, parametri_costo_default.lambda_reg_controllo,
        capacita_ospedaliera_infetti=parametri_costo_default.capacita_ospedaliera_infetti,
    )

    compliance_media_quadratica = np.mean([
        risultato_quadratico.x_star_schedule[i] / max(
            risultato_quadratico.x_bar_schedule[i], 0.01
        )
        for i in range(len(risultato_quadratico.x_star_schedule))
    ]) if T > 0 else np.nan
    compliance_media_logaritmica = np.mean([
        risultato_logaritmico.x_star_schedule[i] / max(
            risultato_logaritmico.x_bar_schedule[i], 0.01
        )
        for i in range(len(risultato_logaritmico.x_star_schedule))
    ]) if T > 0 else np.nan
    gap_medio_quadratica = float(np.mean(
        risultato_quadratico.x_star_schedule - risultato_quadratico.x_bar_schedule
    ))
    gap_medio_logaritmica = float(np.mean(
        risultato_logaritmico.x_star_schedule - risultato_logaritmico.x_bar_schedule
    ))
    giorno_picco_ospedalizzati_quadratica = int(np.argmax(risultato_quadratico.H))
    giorno_picco_ospedalizzati_logaritmica = int(np.argmax(risultato_logaritmico.H))
    picco_ospedalizzati_quadratica = float(np.max(risultato_quadratico.H))
    picco_ospedalizzati_logaritmica = float(np.max(risultato_logaritmico.H))
    decessi_finali_quadratica = float(risultato_quadratico.D[-1])
    decessi_finali_logaritmica = float(risultato_logaritmico.D[-1])

    print("\nParametri utility logaritmica usati (default correnti):")
    print(
        f"  a_logaritmica={a_logaritmica_calibrata:.3f}, "
        f"lambda_rischio_logaritmica={lambda_rischio_logaritmica_calibrata:.3f}, "
        f"rho_rischio={rho_rischio_logaritmica_calibrato:.3f}"
    )

    print("\nRisultati - Utility quadratica:")
    print(f"  Picco infetti: {picco_infetti_quadratica:.0f} (giorno {giorno_picco_quadratica})")
    print(f"  Picco ospedalizzati H: {picco_ospedalizzati_quadratica:.0f} (giorno {giorno_picco_ospedalizzati_quadratica})")
    print(f"  Decessi cumulati finali D(T): {decessi_finali_quadratica:.0f}")
    print(f"  Costo totale epidemico: {costo_totale_quadratica:,.2f}")
    print(f"  Complianza media (x*/x_bar): {compliance_media_quadratica:.3f}")
    print(f"  Gap medio (x* - x_bar): {gap_medio_quadratica:.4f}")

    print("\nRisultati - Utility logaritmica:")
    print(f"  Picco infetti: {picco_infetti_logaritmica:.0f} (giorno {giorno_picco_logaritmica})")
    print(f"  Picco ospedalizzati H: {picco_ospedalizzati_logaritmica:.0f} (giorno {giorno_picco_ospedalizzati_logaritmica})")
    print(f"  Decessi cumulati finali D(T): {decessi_finali_logaritmica:.0f}")
    print(f"  Costo totale epidemico: {costo_totale_logaritmica:,.2f}")
    print(f"  Complianza media (x*/x_bar): {compliance_media_logaritmica:.3f}")
    print(f"  Gap medio (x* - x_bar): {gap_medio_logaritmica:.4f}")

    print("\nDelta logaritmica - quadratica:")
    print(f"  Delta picco infetti: {picco_infetti_logaritmica - picco_infetti_quadratica:+.0f}")
    print(f"  Delta decessi finali: {decessi_finali_logaritmica - decessi_finali_quadratica:+.0f}")
    print(f"  Delta costo totale: {costo_totale_logaritmica - costo_totale_quadratica:+,.2f}")
    print(f"  Delta complianza media: {compliance_media_logaritmica - compliance_media_quadratica:+.3f}")

    if verbose_progress_default:
        print(
            f"\nNumero ottimizzazioni MPC quadratica: "
            f"{len(risultato_quadratico.log_ottimizzazione)}"
        )
        print(
            f"Numero ottimizzazioni MPC logaritmica: "
            f"{len(risultato_logaritmico.log_ottimizzazione)}"
        )

    return {
        "quadratica": risultato_quadratico,
        "logaritmica": risultato_logaritmico,
    }


def genera_grafici_confronto(risultati_confronto):
    """
    Genera i grafici usando i risultati gia' calcolati nel confronto.
    """
    quadratica = risultati_confronto["quadratica"]
    logaritmica = risultati_confronto["logaritmica"]

    plot_dinamica_compartimenti_stackelberg(
        t, quadratica.S, quadratica.I, quadratica.R,
        parametri_epidemiologici_default,
        int(quadratica.I.argmax()),
        H=quadratica.H,
        D=quadratica.D,
        simulation_label="quadratica",
        output_path="sir_compartimenti_stackelberg_quadratica.png",
    )
    plot_controllo_e_comportamento_stackelberg(
        t, quadratica.S, quadratica.I, quadratica.c_schedule,
        quadratica.x_bar_schedule, quadratica.x_star_schedule,
        quadratica.p_rischio_schedule,
        H=quadratica.H,
        parametri_costo=parametri_costo_default,
        simulation_label="quadratica",
        output_path="sir_stackelberg_analisi_quadratica.png",
    )

    plot_dinamica_compartimenti_stackelberg(
        t, logaritmica.S, logaritmica.I, logaritmica.R,
        parametri_epidemiologici_default,
        int(logaritmica.I.argmax()),
        H=logaritmica.H,
        D=logaritmica.D,
        simulation_label="logaritmica",
        output_path="sir_compartimenti_stackelberg_logaritmica.png",
    )
    plot_controllo_e_comportamento_stackelberg(
        t, logaritmica.S, logaritmica.I, logaritmica.c_schedule,
        logaritmica.x_bar_schedule, logaritmica.x_star_schedule,
        logaritmica.p_rischio_schedule,
        H=logaritmica.H,
        parametri_costo=parametri_costo_default,
        simulation_label="logaritmica",
        output_path="sir_stackelberg_analisi_logaritmica.png",
    )


if __name__ == "__main__":
    main()





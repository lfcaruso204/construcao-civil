import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go

# Configuração da página
st.set_page_config(
    page_title="Simulador de Entrega de Obras",
    page_icon="🏗️",
    layout="wide"
)

# -------------------------------------------------------------------------
# 1. GERAÇÃO DE BASE HISTÓRICA HUMANA (Com Fase da Obra e Apontamento 0/1)
# -------------------------------------------------------------------------
@st.cache_data
def gerar_dados_historicos():
    np.random.seed(42)
    meses_nomes = ("Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez")
    prob_chuva_forte = (0.25, 0.22, 0.18, 0.08, 0.05, 0.03, 0.02, 0.03, 0.08, 0.14, 0.20, 0.25)
    prob_chuva_fraca = (0.30, 0.28, 0.25, 0.17, 0.15, 0.12, 0.10, 0.12, 0.17, 0.26, 0.28, 0.30)
    
    fases_dict = {
        1: "1 - Fundação",
        2: "2 - Estrutura",
        3: "3 - Acabamento",
        4: "4 - Entrega"
    }
    
    dados = []
    anos = (2024, 2025, 2026)
    
    for ano in anos:
        for mes_idx in range(12):
            mes_ano_str = f"{meses_nomes[mes_idx]}/{ano}"
            
            for dia in range(1, 31):
                # Dia útil (desconta fins de semana e feriados)
                eh_dia_util = 1 if (dia % 7 not in (0, 6)) and not (mes_idx == 1 and dia in (10, 11, 12)) else 0
                
                # Clima categórico
                p_forte = prob_chuva_forte[mes_idx]
                p_fraca = prob_chuva_fraca[mes_idx]
                p_sol = 1.0 - (p_forte + p_fraca)
                clima = np.random.choice(
                    ("Sol / Nublado", "Chuva Fraca", "Chuva Forte"),
                    p=(p_sol, p_fraca, p_forte)
                )
                clima_num = {"Sol / Nublado": 0, "Chuva Fraca": 1, "Chuva Forte": 2}[clima]
                
                # Distância até a obra (km)
                distancia_km = int(np.random.choice((10, 25, 45, 70, 100)))
                
                # Complexidade e Equipe
                comp_num = int(np.random.choice((1, 2, 3)))
                comp_str = {1: "Pequena", 2: "Média", 3: "Grande"}[comp_num]
                equipe = int(np.random.randint(8, 45))
                
                # Fase da Obra (1 a 4)
                fase_num = int(np.random.choice((1, 2, 3, 4)))
                fase_str = fases_dict[fase_num]
                
                # Lógica realista para Y (0 = Parada, 1 = Teve avanço)
                # Fundação (1) e Estrutura (2) sofrem muito mais com chuva; Acabamento (3) é interno e sofre menos
                if eh_dia_util == 0:
                    prob_trabalho = 0.08 if clima_num == 0 else 0.01
                else:
                    penalidade_clima_fase = clima_num * (1.9 if fase_num in (1, 2) else 0.9)
                    score = (
                        2.6
                        - penalidade_clima_fase
                        - (distancia_km * 0.015)
                        + (equipe * 0.025)
                        - (comp_num * 0.30)
                        + (fase_num * 0.25)
                    )
                    prob_trabalho = 1 / (1 + np.exp(-score))
                
                teve_trabalho_y = int(np.random.rand() < prob_trabalho)
                
                dados.append({
                    "Mês_Ref": mes_ano_str,
                    "Ano": ano,
                    "Mês_Num": mes_idx + 1,
                    "Mês_Nome": meses_nomes[mes_idx],
                    "Dia_Util": eh_dia_util,
                    "Dia_Util_Str": "Sim" if eh_dia_util == 1 else "Não (FDS/Feriado)",
                    "Clima": clima,
                    "Clima_Num": clima_num,
                    "Distancia_km": distancia_km,
                    "Complexidade": comp_str,
                    "Complexidade_Num": comp_num,
                    "Fase": fase_str,
                    "Fase_Num": fase_num,
                    "Equipe_Operarios": equipe,
                    "Teve_Trabalho_Y": teve_trabalho_y
                })
                
    return pd.DataFrame(dados)

df_historico = gerar_dados_historicos()

# -------------------------------------------------------------------------
# 2. TREINAMENTO DO MODELO (Regressão Logística com Fase da Obra)
# -------------------------------------------------------------------------
features_X = ["Dia_Util", "Clima_Num", "Distancia_km", "Equipe_Operarios", "Complexidade_Num", "Fase_Num"]
target_Y = "Teve_Trabalho_Y"

X = df_historico[features_X]
y = df_historico[target_Y]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

modelo = LogisticRegression()
modelo.fit(X_scaled, y)

acuracia = accuracy_score(y, modelo.predict(X_scaled))

# Importância das variáveis
importancia_df = pd.DataFrame({
    "Variável": [
        "Dia Útil (vs FDS/Feriado)",
        "Condição Climática (Chuva)",
        "Distância até a Obra (km)",
        "Tamanho da Equipe",
        "Complexidade da Obra",
        "Fase da Obra (1 a 4)"
    ],
    "Impacto_Relativo": np.abs(modelo.coef_[0]),
    "Efeito": [
        "Positivo (+ Produtividade)",
        "Negativo (- Produtividade)",
        "Negativo (- Produtividade)",
        "Positivo (+ Produtividade)",
        "Negativo (- Ritmo %)",
        "Positivo (+ Constância Interna)"
    ]
}).sort_values(by="Impacto_Relativo", ascending=True)

importancia_df["Importância (%)"] = (importancia_df["Impacto_Relativo"] / importancia_df["Impacto_Relativo"].sum() * 100).round(1)

# -------------------------------------------------------------------------
# 3. INTERFACE DO STREAMLIT - BARRA LATERAL
# -------------------------------------------------------------------------
st.title("🏗️ Simulador de Prazo e Entrega de Obras")
st.markdown("Previsão de entrega baseada em apontamentos diários (`0` ou `1`), fase da obra, clima, distância e ritmo semanal.")

st.sidebar.header("⚙️ Parâmetros das 3 Obras Ativas")

map_comp = {"Pequena": 1, "Média": 2, "Grande": 3}
map_fase = {
    "1 - Fundação": 1,
    "2 - Estrutura": 2,
    "3 - Acabamento": 3,
    "4 - Entrega": 4
}

obras_config = []
defaults = [
    {"nome": "Obra Alpha (Residencial)", "comp": "Grande", "fase": "1 - Fundação", "atual": 20.0, "equipe": 32, "dist": 45},
    {"nome": "Obra Beta (Comercial)", "comp": "Média", "fase": "2 - Estrutura", "atual": 50.0, "equipe": 20, "dist": 25},
    {"nome": "Obra Gama (Galpão)", "comp": "Pequena", "fase": "3 - Acabamento", "atual": 78.0, "equipe": 14, "dist": 85},
]

for idx, d in enumerate(defaults):
    with st.sidebar.expander(f"📌 {d['nome']}", expanded=(idx == 0)):
        nome = st.text_input("Nome da Obra", value=d["nome"], key=f"nome_{idx}")
        comp = st.selectbox(
            "Complexidade",
            ["Pequena", "Média", "Grande"],
            index=["Pequena", "Média", "Grande"].index(d["comp"]),
            key=f"comp_{idx}"
        )
        fase = st.selectbox(
            "Fase Atual da Obra",
            list(map_fase.keys()),
            index=list(map_fase.keys()).index(d["fase"]),
            key=f"fase_{idx}"
        )
        atual = st.slider("% Concluído Atual", 0.0, 95.0, d["atual"], step=1.0, key=f"atual_{idx}")
        dist = st.slider("Distância até a Obra (km)", 5, 150, d["dist"], step=5, key=f"dist_{idx}")
        equipe = st.slider("Equipe Alocada (Operários)", 5, 60, d["equipe"], key=f"eq_{idx}")
        obras_config.append({
            "nome": nome,
            "complexidade": comp,
            "comp_num": map_comp[comp],
            "fase": fase,
            "fase_num": map_fase[fase],
            "atual": atual,
            "distancia": dist,
            "equipe": equipe
        })

st.sidebar.markdown("---")
st.sidebar.header("📅 Horizonte e Cenários")
mes_inicio = st.sidebar.selectbox(
    "Mês de Início da Projeção",
    options=list(range(1, 13)),
    format_func=lambda x: ["Janeiro", "Fevereiro", "Março", "Abril", "Maio", "Junho",
                           "Julho", "Agosto", "Setembro", "Outubro", "Novembro", "Dezembro"][x-1],
    index=0
)
ano_inicio = st.sidebar.number_input("Ano de Início", min_value=2026, max_value=2030, value=2027)
horizonte_meses = st.sidebar.slider("Simular até (meses)", 6, 36, 18)

st.sidebar.subheader("Ajuste dos Cenários (Ritmo Semanal)")
st.sidebar.caption("Base padrão (Mais Provável): ~5 dias úteis/semana ajustados pelo histórico.")

dias_sem_otimista = st.sidebar.slider(
    "Cenário Otimista (Dias trabalhados / semana)",
    min_value=5.0, max_value=7.0, value=6.0, step=0.5,
    help="Ex: Trabalhar aos sábados ou mutirão em tempo seco (Base = 5 dias/sem)"
)
dias_sem_pessimista = st.sidebar.slider(
    "Cenário Pessimista (Dias trabalhados / semana)",
    min_value=2.0, max_value=4.5, value=3.5, step=0.5,
    help="Ex: Perda de dias por chuvas fortes, atraso de material ou faltas (Base = 5 dias/sem)"
)

fator_otimista = dias_sem_otimista / 5.0
fator_pessimista = dias_sem_pessimista / 5.0

# -------------------------------------------------------------------------
# 4. MOTOR DE SIMULAÇÃO FUTURA (Com Evolução de Fase)
# -------------------------------------------------------------------------
meses_nomes = ("Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez")
dias_uteis_mes = (21, 18, 22, 20, 21, 21, 23, 22, 21, 22, 19, 20)
clima_medio_mes = (0.80, 0.72, 0.61, 0.33, 0.25, 0.18, 0.14, 0.18, 0.33, 0.54, 0.68, 0.80)

avanco_por_dia_util = {
    1: 0.75,  # Obra Pequena
    2: 0.48,  # Obra Média
    3: 0.32   # Obra Grande
}

peso_velocidade_fase = {
    1: 0.85,  # 1 - Fundação: mais lenta e pesada
    2: 1.00,  # 2 - Estrutura: ritmo padrão
    3: 1.10,  # 3 - Acabamento: frentes simultâneas aceleram
    4: 0.90   # 4 - Entrega: vistorias e arremates finais
}

def detectar_fase_por_pct(pct, fase_inicial_num):
    if pct < 25:
        fase_calc = 1
    elif pct < 60:
        fase_calc = 2
    elif pct < 90:
        fase_calc = 3
    else:
        fase_calc = 4
    return max(fase_inicial_num, fase_calc)

def simular_obra(obra):
    registros = []
    acum_prov = obra["atual"]
    acum_otim = obra["atual"]
    acum_pess = obra["atual"]
    
    mes_entrega_prov = None
    mes_entrega_otim = None
    mes_entrega_pess = None
    
    registros.append({
        "Mês_Seq": 0,
        "Período": "Início",
        "Fase_Estimada": obra["fase"],
        "Mais Provável (%)": acum_prov,
        "Otimista (%)": acum_otim,
        "Pessimista (%)": acum_pess,
        "Dias_Produtivos_Est": 0.0,
        "Dias_Uteis_Cal": 0
    })
    
    for m in range(1, horizonte_meses + 1):
        idx_mes = (mes_inicio - 1 + m - 1) % 12
        ano_atual = ano_inicio + ((mes_inicio - 1 + m - 1) // 12)
        periodo_str = f"{meses_nomes[idx_mes]}/{ano_atual}"
        
        d_uteis = dias_uteis_mes[idx_mes]
        clima_m = clima_medio_mes[idx_mes]
        
        fase_atual_num = detectar_fase_por_pct(acum_prov, obra["fase_num"])
        nome_fase_atual = {1: "1 - Fundação", 2: "2 - Estrutura", 3: "3 - Acabamento", 4: "4 - Entrega"}[fase_atual_num]
        
        X_fut = pd.DataFrame([{
            "Dia_Util": 1,
            "Clima_Num": clima_m,
            "Distancia_km": obra["distancia"],
            "Equipe_Operarios": obra["equipe"],
            "Complexidade_Num": obra["comp_num"],
            "Fase_Num": fase_atual_num
        }])
        X_fut_scaled = scaler.transform(X_fut)
        prob_dia_produtivo = modelo.predict_proba(X_fut_scaled)[0][1]
        
        dias_prod_prov = d_uteis * prob_dia_produtivo
        rendimento_diario = avanco_por_dia_util[obra["comp_num"]] * peso_velocidade_fase[fase_atual_num]
        
        avanco_prov = dias_prod_prov * rendimento_diario
        avanco_otim = avanco_prov * fator_otimista
        avanco_pess = avanco_prov * fator_pessimista
        
        acum_prov = min(100.0, acum_prov + avanco_prov)
        acum_otim = min(100.0, acum_otim + avanco_otim)
        acum_pess = min(100.0, acum_pess + avanco_pess)
        
        if acum_prov >= 100.0 and mes_entrega_prov is None:
            mes_entrega_prov = (m, periodo_str)
        if acum_otim >= 100.0 and mes_entrega_otim is None:
            mes_entrega_otim = (m, periodo_str)
        if acum_pess >= 100.0 and mes_entrega_pess is None:
            mes_entrega_pess = (m, periodo_str)
            
        registros.append({
            "Mês_Seq": m,
            "Período": periodo_str,
            "Fase_Estimada": nome_fase_atual,
            "Mais Provável (%)": round(acum_prov, 1),
            "Otimista (%)": round(acum_otim, 1),
            "Pessimista (%)": round(acum_pess, 1),
            "Dias_Produtivos_Est": round(dias_prod_prov, 1),
            "Dias_Uteis_Cal": d_uteis
        })
        
    return pd.DataFrame(registros), mes_entrega_prov, mes_entrega_otim, mes_entrega_pess

# -------------------------------------------------------------------------
# 5. VISUALIZAÇÃO PRINCIPAL
# -------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Prazos e Cenários das Obras",
    "🌦️ Sazonalidade, Fase & Distância",
    "🧠 Base Histórica (X e Y) & Importância"
])

# --- ABA 1: PRAZOS E CENÁRIOS ---
with tab1:
    st.subheader("Prazo Estimado até a Conclusão de Cada Obra")
    
    cols = st.columns(3)
    simulacoes = {}
    
    for i, obra in enumerate(obras_config):
        df_sim, ent_prov, ent_otim, ent_pess = simular_obra(obra)
        simulacoes[obra["nome"]] = df_sim
        
        txt_prov = f"{ent_prov[0]} meses ({ent_prov[1]})" if ent_prov else f"+ de {horizonte_meses} meses"
        txt_otim = f"{ent_otim[0]}m ({ent_otim[1]})" if ent_otim else f">{horizonte_meses}m"
        txt_pess = f"{ent_pess[0]}m ({ent_pess[1]})" if ent_pess else f">{horizonte_meses}m"
        
        with cols[i]:
            st.markdown(f"### {obra['nome']}")
            st.caption(f"Porte: **{obra['complexidade']}** | Fase: **{obra['fase']}**")
            st.caption(f"Distância: **{obra['distancia']} km** | Equipe: **{obra['equipe']} operários**")
            st.progress(int(obra["atual"]), text=f"Avanço Atual: {obra['atual']:.0f}%")
            
            st.metric(
                label="⏱️ Tempo até Conclusão (Mais Provável)",
                value=txt_prov
            )
            st.markdown(f"""
            * 🟢 **Otimista ({dias_sem_otimista:.1f} d/sem):** {txt_otim}
            * 🔴 **Pessimista ({dias_sem_pessimista:.1f} d/sem):** {txt_pess}
            """)

    st.markdown("---")
    st.subheader("Evolução do Cronograma (Curva S por Cenário)")
    
    obra_sel = st.selectbox("Selecione a obra para visualizar a curva:", [o["nome"] for o in obras_config])
    df_plot = simulacoes[obra_sel]
    
    fig_curva = go.Figure()
    fig_curva.add_trace(go.Scatter(
        x=df_plot["Período"], y=df_plot["Otimista (%)"],
        mode="lines+markers", name=f"Otimista ({dias_sem_otimista:.1f} dias/sem)",
        line=dict(color="#2ecc71", width=2, dash="dash")
    ))
    fig_curva.add_trace(go.Scatter(
        x=df_plot["Período"], y=df_plot["Mais Provável (%)"],
        mode="lines+markers", name="Mais Provável (Base Histórica)",
        line=dict(color="#3498db", width=4)
    ))
    fig_curva.add_trace(go.Scatter(
        x=df_plot["Período"], y=df_plot["Pessimista (%)"],
        mode="lines+markers", name=f"Pessimista ({dias_sem_pessimista:.1f} dias/sem)",
        line=dict(color="#e74c3c", width=2, dash="dot")
    ))
    
    fig_curva.add_hline(y=100, line_dash="solid", line_color="gray", annotation_text="Conclusão (100%)")
    fig_curva.update_layout(
        yaxis_title="% Concluído",
        xaxis_title="Mês / Ano",
        yaxis_range=[0, 105],
        hovermode="x unified",
        height=400
    )
    st.plotly_chart(fig_curva, use_container_width=True)
    
    with st.expander("📋 Ver Detalhamento Mês a Mês (Fase, Dias Produtivos e % Acumulado)"):
        st.dataframe(df_plot, use_container_width=True)

# --- ABA 2: SAZONALIDADE, FASE & DISTÂNCIA ---
with tab2:
    st.subheader("Como Clima, Fase da Obra e Distância Afetam os Dias Trabalhados")
    
    col_s1, col_s2, col_s3 = st.columns(3)
    
    with col_s1:
        saz_mes = df_historico[df_historico["Dia_Util"] == 1].groupby(["Mês_Num", "Mês_Nome"])["Teve_Trabalho_Y"].mean().reset_index()
        saz_mes["Aproveitamento (%)"] = (saz_mes["Teve_Trabalho_Y"] * 100).round(1)
        
        fig_saz = px.bar(
            saz_mes, x="Mês_Nome", y="Aproveitamento (%)",
            color="Aproveitamento (%)", color_continuous_scale="Teal",
            title="Aproveitamento por Mês (%)"
        )
        fig_saz.update_yaxes(range=[0, 100])
        st.plotly_chart(fig_saz, use_container_width=True)
        
    with col_s2:
        fase_grp = df_historico[df_historico["Dia_Util"] == 1].groupby(["Fase_Num", "Fase"])["Teve_Trabalho_Y"].mean().reset_index()
        fase_grp["Aproveitamento (%)"] = (fase_grp["Teve_Trabalho_Y"] * 100).round(1)
        
        fig_fase = px.bar(
            fase_grp, x="Fase", y="Aproveitamento (%)",
            color="Fase", title="Aproveitamento por Fase da Obra (%)"
        )
        fig_fase.update_yaxes(range=[0, 100])
        fig_fase.update_layout(showlegend=False)
        st.plotly_chart(fig_fase, use_container_width=True)

    with col_s3:
        dist_grp = df_historico[df_historico["Dia_Util"] == 1].groupby("Distancia_km")["Teve_Trabalho_Y"].mean().reset_index()
        dist_grp["Dias Produtivos / Mês"] = (dist_grp["Teve_Trabalho_Y"] * 21).round(1)
        
        fig_dist = px.line(
            dist_grp, x="Distancia_km", y="Dias Produtivos / Mês",
            markers=True, title="Impacto da Distância (km)"
        )
        fig_dist.update_traces(line_color="#e67e22", line_width=3)
        st.plotly_chart(fig_dist, use_container_width=True)

# --- ABA 3: BASE HISTÓRICA & IMPORTÂNCIA DAS VARIÁVEIS ---
with tab3:
    st.subheader("O que Mais Impacta a Produtividade? (Importância das Variáveis)")
    
    col_imp1, col_imp2 = st.columns([2, 1])
    with col_imp1:
        fig_imp = px.bar(
            importancia_df,
            x="Importância (%)",
            y="Variável",
            orientation="h",
            color="Efeito",
            text="Importância (%)",
            color_discrete_map={
                "Positivo (+ Produtividade)": "#2ecc71",
                "Negativo (- Produtividade)": "#e74c3c",
                "Negativo (- Ritmo %)": "#f39c12",
                "Positivo (+ Constância Interna)": "#3498db"
            },
            title="Peso de Cada Fator na Probabilidade de Avanço Diário"
        )
        fig_imp.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_imp.update_xaxes(range=[0, max(importancia_df["Importância (%)"]) * 1.2])
        st.plotly_chart(fig_imp, use_container_width=True)
        
    with col_imp2:
        st.info(f"**Acurácia do Modelo Histórico:** `{acuracia:.1%}`")
        st.markdown("""
        **Como interpretar:**
        * **Dia Útil e Clima** lideram o impacto na parada ou andamento diário.
        * **Fase da Obra:** Fundação e Estrutura (expostas) sofrem mais paralisações climáticas que Acabamento e Entrega.
        * **Distância (km)** reduz os dias efetivos por deslocamento e logística.
        """)

    st.markdown("---")
    st.subheader("🗄️ Base Histórica de Apontamentos (Preenchimento Simples)")
    st.markdown("Registros usados para treinar o modelo (`Y = 1` significa dia com avanço; `Y = 0` significa dia parado):")
    
    st.dataframe(
        df_historico[[
            "Mês_Ref", "Dia_Util_Str", "Clima", "Fase", "Distancia_km",
            "Complexidade", "Equipe_Operarios", "Teve_Trabalho_Y"
        ]].rename(columns={
            "Mês_Ref": "Mês/Ano",
            "Dia_Util_Str": "Dia Útil (X)",
            "Clima": "Clima (X)",
            "Fase": "Fase da Obra (X)",
            "Distancia_km": "Distância km (X)",
            "Complexidade": "Porte (X)",
            "Equipe_Operarios": "Equipe (X)",
            "Teve_Trabalho_Y": "Teve Avanço? (Y: 0 ou 1)"
        }),
        use_container_width=True
    )

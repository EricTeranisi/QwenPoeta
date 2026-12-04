"""
app.py - Interface visual (Frontend) em Streamlit para o Qwen.

Oferece:
- Chat interativo com streaming em tempo real (token a token).
- Controles de parâmetros traduzidos para linguagem amigável (sem jargões técnicos).
- Seletor de Velocidade vs. Inteligência baseado nos parâmetros (550M, 1.5B, 3B, 7B).
- Criação e gerenciamento de modelos Qwen personalizados sob demanda.
"""

import time
from uuid import uuid4
from html import escape
import requests
import streamlit as st
import qwen_backend

# Configuração da página do Streamlit
st.set_page_config(
    page_title="Qwen Studio - Controle Visual & Personalização",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados para refinamento visual
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .badge-card {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 15px;
        border-left: 4px solid #4f46e5;
    }
    .stAlert {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Inicialização de Session States
if "conversas_poetas" not in st.session_state:
    st.session_state.conversas_poetas = {}

if "preset_selected" not in st.session_state:
    st.session_state.preset_selected = "💡 Equilíbrio Geral"

if "system_prompt_custom" not in st.session_state:
    st.session_state.system_prompt_custom = qwen_backend.PERSONALIDADES_PADRAO["🤖 Assistente Geral (Neutro & Prestativo)"]

# Verifica conectividade com o Ollama
ollama_online = qwen_backend.check_ollama_status()
available_models = qwen_backend.get_available_models() if ollama_online else []

# -------------------------------------------------------------
# BARRA LATERAL: CONTROLES E CONFIGURAÇÕES AMIGÁVEIS
# -------------------------------------------------------------
with st.sidebar:
    st.title("🎛️ Painel de Controle")

    if not ollama_online:
        st.error("⚠️ **Ollama Offline**\nO serviço local do Ollama não foi detectado em `localhost:11434`.")
        st.info("Execute `ollama serve` no terminal para iniciar o serviço.")
    else:
        st.success("🟢 **Ollama Conectado**", icon="✅")

    st.markdown("---")

    # 1. ESCOLHA DE INTELIGÊNCIA vs. VELOCIDADE
    st.subheader("⚡ Inteligência vs. Velocidade")
    st.caption("Escolha o tamanho do modelo Qwen conforme sua necessidade de rapidez ou poder de raciocínio:")

    # Opções padrão organizadas por tamanho
    standard_names = list(qwen_backend.STANDARD_QWEN_MODELS.keys())
    standard_labels = [qwen_backend.STANDARD_QWEN_MODELS[k]["label"] for k in standard_names]

    # Modelos customizados existentes
    custom_models = [m for m in available_models if not m["is_standard"]]

    # Modo de seleção: Modelos Padrão ou Personalizados
    selection_mode = st.radio(
        "Origem do Modelo:",
        ["Modelos Qwen Oficiais", *(modelo["name"] for modelo in custom_models)],
        format_func=lambda nome: nome.removesuffix(":latest"),
        key="origem_modelo",
    )

    if selection_mode == "Modelos Qwen Oficiais":
        # Seletor baseado nos modelos padrão
        selected_index = 2  # Padrão: 3B (Equilíbrio)
        selected_label = st.selectbox(
            "Tamanho do Modelo:",
            options=standard_labels,
            index=selected_index,
            help="Modelos menores são ultra rápidos; modelos maiores raciocinam melhor.",
        )
        selected_model = standard_names[standard_labels.index(selected_label)]
        model_info = qwen_backend.STANDARD_QWEN_MODELS[selected_model]

        st.caption(f"ℹ️ **{model_info['params']}**")
        col_v, col_i = st.columns(2)
        with col_v:
            st.metric("Velocidade", model_info["speed"].split()[0])
        with col_i:
            st.metric("Inteligência", model_info["intelligence"].split()[0])
        st.info(model_info["description"])

        st.markdown("---")

        # 2. PRESETS PRONTOS
        st.subheader("🎯 Estilo de Resposta (Presets)")
        selected_preset_name = st.selectbox(
            "Configuração rápida:",
            list(qwen_backend.PRESETS.keys()),
            index=list(qwen_backend.PRESETS.keys()).index(st.session_state.preset_selected),
            help="Escolha um estilo pronto para ajustar automaticamente os controles abaixo.",
        )
        preset_data = qwen_backend.PRESETS[selected_preset_name]
        st.caption(preset_data["description"])

        # 3. CONTROLES AMIGÁVEIS (SLIDERS)
        is_custom_mode = selected_preset_name == "⚙️ Ajuste Manual"

        with st.expander("🛠️ Ajustar Parâmetros em Detalhes", expanded=is_custom_mode):
            criatividade = st.slider(
                "🎨 Criatividade & Espontaneidade",
                min_value=0.0,
                max_value=1.5,
                value=float(preset_data["criatividade"]),
                step=0.05,
                disabled=not is_custom_mode,
                help="Técnico: 'temperature'. 0.0 produz respostas exatas e diretas. Valores altos (1.0+) tornam as respostas mais criativas e imprevisíveis.",
            )
            st.caption("⬅️ Mais Lógico / Factual | Mais Criativo / Imaginativo ➡️")

            vocabulario = st.slider(
                "📚 Variedade de Vocabulário",
                min_value=0.1,
                max_value=1.0,
                value=float(preset_data["vocabulario"]),
                step=0.05,
                disabled=not is_custom_mode,
                help="Técnico: 'top_p'. Controla a diversidade de palavras consideradas. Valores menores usam palavras mais comuns; valores maiores enriquecem o vocabulário.",
            )

            foco = st.slider(
                "🎯 Foco e Concentração de Ideias",
                min_value=1,
                max_value=100,
                value=int(preset_data["foco"]),
                step=1,
                disabled=not is_custom_mode,
                help="Técnico: 'top_k'. Determina quantas alternativas principais de palavras são avaliadas a cada instante.",
            )

            tamanho_maximo = st.select_slider(
                "📏 Tamanho Máximo da Resposta",
                options=[256, 512, 1024, 2048, 4096],
                value=int(preset_data["tamanho_maximo"]),
                format_func=lambda x: f"{x} tokens (~{round(x*0.75)} palavras)",
                disabled=not is_custom_mode,
                help="Técnico: 'num_predict'. Limita o comprimento do texto gerado para evitar respostas muito longas ou truncadas.",
            )

            antirrepeticao = st.slider(
                "🛡️ Filtro Antirrepetição",
                min_value=1.0,
                max_value=1.5,
                value=float(preset_data.get("antirrepeticao", 1.1)),
                step=0.05,
                disabled=not is_custom_mode,
                help="Técnico: 'repeat_penalty'. Impede que o modelo fique repetindo as mesmas frases ou ideias. Não causa lentidão.",
            )
            st.caption("1.0 = Sem penalidade | 1.15 = Fluido e variado (Recomendado)")

        # 4. RECURSOS EXTRAS (SEM PERDA DE VELOCIDADE)
        with st.expander("⚡ Opções Extras (Sem Perda de Desempenho)", expanded=False):
            json_mode = st.toggle(
                "📦 Modo JSON Estruturado",
                value=False,
                help="Força o Qwen a retornar dados estritamente em formato JSON válido, ideal para automações.",
            )

            usar_seed = st.checkbox(
                "🎯 Semente Fixa (Respostas Idênticas)",
                value=False,
                help="Faz com que a mesma pergunta com os mesmos parâmetros sempre resulte exatamente na mesma resposta.",
            )
            seed_val = None
            if usar_seed:
                seed_val = st.number_input("Número da Semente:", value=42, step=1)

            parada_input = st.text_input(
                "🛑 Palavra de Parada (Opcional):",
                placeholder="Ex: FIM, ---, [FIM]",
                help="Se o modelo gerar esta palavra ou símbolo, a geração será interrompida instantaneamente.",
            )
            stop_sequences = [parada_input.strip()] if parada_input and parada_input.strip() else None

        st.markdown("---")

    else:
        selected_model = selection_mode
        mensagens = st.session_state.conversas_poetas.setdefault(selected_model, [])
        if st.button("🗑️ Limpar Conversa", use_container_width=True):
            mensagens.clear()

ROTULOS_PERFIL = {
    "Estrutura do Poema": "Estrutura do Poema",
    "Esquema de Rimas": "Esquemas de Rimas",
    "Métrica": "Classificação do Verso",
    "Período Literário": "Período Literário",
    "Poeta Referência": "Poeta Referência",
}
CABECALHO_PERFIL = "Escreva poemas em português seguindo este perfil:"


def ler_perfil(prompt):
    regras, _, outras = prompt.partition("\n\n")
    linhas = regras.splitlines()
    perfil = {}
    if linhas and linhas[0] == CABECALHO_PERFIL:
        perfil["Outras Personalizações do Poeta"] = outras.strip()
        for linha in linhas[1:]:
            if not linha.strip():
                break
            campo, separador, valor = linha.partition(":")
            if separador and campo in ROTULOS_PERFIL:
                perfil[campo] = valor.strip()
    return perfil


if selection_mode != "Modelos Qwen Oficiais":
    (tab_conversa,) = st.tabs(["Faça o seu Poema"])
    with tab_conversa:
        st.subheader(selected_model.removesuffix(":latest"))
        try:
            detalhes = requests.post(
                f"{qwen_backend.OLLAMA_BASE_URL}/api/show",
                json={"model": selected_model},
                timeout=5,
            )
            detalhes.raise_for_status()
            perfil_salvo = ler_perfil(detalhes.json().get("system") or "")
        except (requests.RequestException, ValueError):
            st.warning("Não foi possível carregar as características deste poeta.")
        else:
            linhas = [
                f"• {rotulo}: {perfil_salvo.get(campo) or '---'}"
                for campo, rotulo in ROTULOS_PERFIL.items()
            ]
            outras = perfil_salvo.get("Outras Personalizações do Poeta") or "---"
            linhas.append(f"• Outras Personalizações do Poeta: {outras}")
            dica = escape("\n".join(linhas), quote=True)
            st.markdown(
                f'<span title="{dica}" style="cursor: help">ⓘ Características do poeta</span>',
                unsafe_allow_html=True,
            )

        revisao_avaliacao = None
        for indice, mensagem in enumerate(mensagens):
            with st.chat_message(mensagem["role"]):
                st.markdown(mensagem.get("display", mensagem["content"]))
                if mensagem["role"] == "assistant":
                    identificador = mensagem.setdefault("id", uuid4().hex)
                    avaliacao = mensagem.get("avaliacao", {})
                    with st.expander("Avaliar este poema"):
                        st.caption("1 = muito insatisfatório · 5 = muito satisfatório. "
                                   "As notas ficam nesta sessão e são apagadas ao limpar a conversa.")
                        criterios = {
                            "criatividade": ("Criatividade", "Originalidade das ideias e imagens do poema."),
                            "coerencia": ("Coerência", "Clareza e conexão entre as ideias do poema."),
                            "adequacao_estilo": ("Adequação ao estilo solicitado", "Respeito à estrutura, às rimas e ao estilo pedidos."),
                        }
                        with st.form(f"avaliacao_{identificador}"):
                            notas = {}
                            for coluna, (criterio, (rotulo, ajuda)) in zip(st.columns(3), criterios.items()):
                                nota_salva = avaliacao.get(criterio)
                                notas[criterio] = coluna.selectbox(
                                    rotulo, options=[1, 2, 3, 4, 5],
                                    index=nota_salva - 1 if nota_salva is not None else None,
                                    placeholder="Selecione uma nota", help=ajuda,
                                    key=f"nota_{identificador}_{criterio}",
                                )
                            salvar = st.form_submit_button("Salvar avaliação")
                        if salvar:
                            if any(nota is None for nota in notas.values()):
                                st.warning("Selecione uma nota para os três critérios.")
                            else:
                                mensagem["avaliacao"] = notas
                                avaliacao = notas
                                st.success("Avaliação salva!")
                        if avaliacao:
                            st.caption("Notas salvas: " + " · ".join(
                                f"{criterios[criterio][0]}: {nota}/5"
                                for criterio, nota in avaliacao.items()
                            ))
                            if st.button("Revisar com estas notas", key=f"aplicar_{identificador}", disabled=not ollama_online):
                                revisao_avaliacao = (indice, mensagem)

        melhoria = None
        if mensagens and mensagens[-1]["role"] == "assistant":
            st.caption("Melhore o último poema:")
            colunas = st.columns(len(qwen_backend.MELHORIAS_POEMA))
            for coluna, rotulo in zip(colunas, qwen_backend.MELHORIAS_POEMA):
                if coluna.button(rotulo, key=f"melhoria_{selected_model}_{rotulo}",
                                 disabled=not ollama_online, use_container_width=True):
                    melhoria = rotulo

    pedido = st.chat_input("Sobre o que você quer escrever?")
    if pedido or melhoria or revisao_avaliacao:
        if not ollama_online:
            st.error("O Ollama está desconectado. Inicie o serviço para gerar o poema.")
            st.stop()
        alvo = revisao_avaliacao[1] if revisao_avaliacao else mensagens[-1] if melhoria else None
        conteudo = (qwen_backend.montar_prompt_avaliacao(alvo["avaliacao"], alvo["content"])
                    if revisao_avaliacao else
                    qwen_backend.montar_prompt_melhoria(melhoria, alvo["content"])
                    if melhoria else pedido)
        nova_mensagem = {"role": "user", "content": conteudo}
        if melhoria:
            nova_mensagem["display"] = f"✨ Melhoria solicitada: {melhoria}"
        if revisao_avaliacao:
            nova_mensagem["display"] = "✨ Revisão solicitada com base nas notas do poema selecionado."
        historico = mensagens[:revisao_avaliacao[0] + 1] if revisao_avaliacao else mensagens
        contexto = [{"role": m["role"], "content": m["content"]}
                    for m in [*historico, nova_mensagem]]
        with tab_conversa:
            with st.chat_message("user"):
                st.markdown(nova_mensagem.get("display", conteudo))
            with st.chat_message("assistant"):
                try:
                    if alvo is not None:
                        with st.spinner("Revisando o poema com seu feedback..."):
                            resposta = qwen_backend.revisar_poema(selected_model, contexto, alvo["content"])
                        st.markdown(resposta)
                    else:
                        resposta = st.write_stream(qwen_backend.stream_chat(
                            model=selected_model, messages=contexto, options={}, raise_errors=True,
                        ))
                    if not isinstance(resposta, str) or not resposta.strip():
                        raise ValueError("O modelo não retornou um poema. Tente novamente.")
                except Exception as erro:
                    st.error(f"Não foi possível concluir a geração: {erro}")
                else:
                    mensagens.extend([nova_mensagem, {"role": "assistant", "content": resposta}])
                    st.rerun()
    st.stop()

# -------------------------------------------------------------
# ÁREA PRINCIPAL: CRIAÇÃO DE MODELO
# -------------------------------------------------------------
st.markdown('<div class="main-title">🧠 Qwen Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Ajuste o comportamento do Qwen, controle velocidade vs. inteligência e crie seu poeta personalizado.</div>',
    unsafe_allow_html=True,
)

(tab_creator,) = st.tabs(["🛠️ Criar Poeta Qwen Personalizado"])

# =============================================================
# CRIADOR DE QWEN PERSONALIZADO
# =============================================================
with tab_creator:
    st.subheader("🛠️ Crie um Poeta Qwen")

    custom_name = st.text_input(
        "Nome do Poeta:",
        help="Use letras minúsculas e hífens. Exemplo: meu-qwen-escritor",
    )

    poetas_por_periodo = {
        "Trovadorismo": ["Dom Dinis", "Martim Codax", "João Garcia de Guilhade"],
        "Classicismo": ["Luís de Camões", "Sá de Miranda", "António Ferreira"],
        "Barroco": ["Gregório de Matos", "Manuel Botelho de Oliveira", "Bento Teixeira"],
        "Arcadismo": ["Cláudio Manuel da Costa", "Tomás Antônio Gonzaga", "Basílio da Gama"],
        "Romantismo": ["Gonçalves Dias", "Álvares de Azevedo", "Castro Alves"],
        "Realismo/Naturalismo": ["Cesário Verde", "Antero de Quental", "Guerra Junqueiro"],
        "Parnasianismo": ["Olavo Bilac", "Raimundo Correia", "Alberto de Oliveira"],
        "Simbolismo": ["Cruz e Sousa", "Alphonsus de Guimaraens", "Camilo Pessanha"],
        "Pré-Modernismo": ["Augusto dos Anjos", "Raul de Leoni", "Gilka Machado"],
        "Modernismo": ["Mário de Andrade", "Manuel Bandeira", "Carlos Drummond de Andrade"],
        "Contemporâneo": ["Adélia Prado", "Conceição Evaristo", "Paulo Leminski"],
        "Personalizado": [],
    }

    def escolha_personalizavel(rotulo, opcoes):
        escolha = st.selectbox(rotulo, [*opcoes, "Personalizado"])
        if escolha == "Personalizado":
            return st.text_input(f"{rotulo} — descreva sua escolha").strip()
        return escolha

    perfil = {
        "Estrutura do Poema": escolha_personalizavel("Estrutura do Poema", [
            "Soneto", "Cordel/Sextilha", "Ode", "Balada", "Verso Livre",
        ]),
        "Esquema de Rimas": escolha_personalizavel("Esquema de Rimas", [
            "Alternadas (ABAB)", "Emparelhadas (AABB)", "Interpoladas (ABBA)", "Versos Brancos",
        ]),
        "Métrica": escolha_personalizavel("Classificação do Verso: Métrica / Sílabas Poéticas", [
            "Redondilha Menor (5 sílabas)", "Redondilha Maior (7 sílabas)", "Octossílabo (8 sílabas)",
            "Decassílabo (10 sílabas)", "Alexandrino (12 sílabas)",
        ]),
    }
    periodo = st.selectbox("Período Literário Referência", list(poetas_por_periodo))
    perfil["Período Literário"] = (
        st.text_input("Qual período literário?").strip() if periodo == "Personalizado" else periodo
    )
    poeta = st.selectbox("Poeta Referência", [*poetas_por_periodo[periodo], "De sua escolha"], key=f"poeta_{periodo}")
    perfil["Poeta Referência"] = st.text_input("Qual poeta?").strip() if poeta == "De sua escolha" else poeta

    custom_system_prompt = st.text_area(
        "Outras personalizações do poeta",
        placeholder="Exemplo:\nVocê é um especialista na literatura barroca. Escreva como Gregório de Matos, porém com um tom mais humorítisco nos poemas.",
        height=130,
    )

    st.info(
        "💡 Ao criar, este modelo ficará gravado no seu Ollama e poderá ser utilizado a qualquer momento nesta interface ou no terminal!"
    )

    submit_create = st.button("🚀 Criar Modelo Personalizado", use_container_width=True)

    if submit_create:
        if not custom_name or not custom_name.strip():
            st.error("Por favor, informe um nome para o seu modelo personalizado.")
        elif not ollama_online:
            st.error("O Ollama está desconectado. Inicie o serviço para criar o modelo.")
        else:
            with st.spinner(f"Criando o modelo '{custom_name}' a partir de '{selected_model}'... Isso leva poucos segundos."):
                params = {
                    "temperature": criatividade,
                    "top_p": vocabulario,
                    "top_k": foco,
                    "num_predict": tamanho_maximo,
                    "repeat_penalty": antirrepeticao,
                }
                regras = "\n".join(f"{campo}: {valor}" for campo, valor in perfil.items() if valor)
                prompt = f"{CABECALHO_PERFIL}\n{regras}"
                if custom_system_prompt.strip():
                    prompt += f"\n\n{custom_system_prompt.strip()}"
                success, message = qwen_backend.create_custom_model(
                    name=custom_name,
                    base_model=selected_model,
                    system_prompt=prompt,
                    parameters=params,
                )

            if success:
                st.success(f"🎉 {message}")
                st.balloons()
                time.sleep(1.5)
                st.rerun()
            else:
                st.error(f"Erro ao criar modelo: {message}")

    st.markdown("---")

    # Lista e gerenciamento de modelos customizados existentes
    st.subheader("📋 Seus Modelos Personalizados")
    existing_custom = [m for m in available_models if not m["is_standard"]]

    if not existing_custom:
        st.caption("Você ainda não possui modelos personalizados adicionais.")
    else:
        for cm in existing_custom:
            col_m1, col_m2, col_m3 = st.columns([3, 1, 1])
            with col_m1:
                st.write(f"**{cm['name']}** ({cm['size_gb']} GB)")
            with col_m2:
                st.caption("Gravado localmente")
            with col_m3:
                # Botão de exclusão com chave única
                if st.button("🗑️ Excluir", key=f"del_{cm['name']}"):
                    del_ok, del_msg = qwen_backend.delete_custom_model(cm["name"])
                    if del_ok:
                        st.session_state.conversas_poetas.pop(cm["name"], None)
                        st.success(del_msg)
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(del_msg)

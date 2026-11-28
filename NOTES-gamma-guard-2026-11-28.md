# Guard de gamas & contenção — patch pronto para revisão (2026-11-28 de madrugada)

## O que este patch faz (candidato a PR raiz)

1. **`Executor::GammaGuard()`** (executor.cpp/.hpp): mantém uma cópia-mestra
   host das 96 gamas HC (`hc_attn.norm` + `hc_ffn.norm`, ~3,8 MB) e ao fim do
   loop de camadas e no fim de cada Forward confere byte a byte; divergiu,
   restaura do mestre. **Inerte por design no GGUF base**: arma somente quando
   `GetHcWindowOps("qwen38_flash_next") != nullptr` (módulo de flavors dono da
   janela HC). Kill-switch: `GUFO_GAMMA_GUARD=0`. Durante capture de graph HIP
   o guard pula (cópias quebram capture; births observados são todos eager).

2. **Contenção intra-pass**: após o loop de camadas, se `n <= 8` e o guard
   achou drift, o pass falha com `gamma drift contained` **antes** do head
   lm_head/sampler consumir as ativações envenenadas do próprio pass. (Sem
   isso, o restaurar-only no fim morre igual: o sampler consome NaN no mesmo
   pass — confirmado empiricamente no run w41.)

## Evidência da causa (uma página, dois endereços)

- Birth reincidente e determinístico: pass 8, ntok=1, eager, site `fin_moe`
  layer 0; gammas `blk.5/6.hc_attn_norm.weight`, MESMO offset
  (first word 123, 143 palavras alteradas, todas `0xFFFFFFFF`/NaN), entre 4
  runs e 3 binários.
- O byte-pattern do veneno é a **tabela de ids do draft MTP** (memset 0xFF =
  slots vazios + ids reais intercalados). No instante do birth, o ponteiro
  `session.mtp_.draft_ids` do próprio Session devolve hipErrorInvalidValue em
  hipMemcpy D2H — a VA da tabela estava **sem backing**. Uma página física
  (4 KiB) servindo dois VA ⇒ `PagePark::Park` (state_shared_page.cpp)
  remapa páginas sem exigir que foram desmapeadas da casa anterior
  (`RemapBarrier::Clean` tolera janela de até um barrier inteiro).
- Por que só com `--cache-ram-bytes` ON, MTP e flavors: as três coisas juntas
  são os clientes do PagePark; cache OFF ou MTP OFF ou sem gsq ⇒ nada chama
  Park com pressão ⇒ a colisão nunca ocorre. GGUF base (mesmo cache ON) não
  carrega o módulo ⇒ nunca registra estado parkável ⇒ limpo (regra do dono
  verificada no braço flash-next-base).

## Fix raiz sugerido (para o PR de verdade)

Em `PagePark::Park`/`PagePool::Acquire`: **recusar handle que ainda esteja
mapeado em qualquer VA** — ledger obrigatório handle→VA com unmap síncrono
no Release (ou segurar `shared_ptr<SharedPage>` enquanto existir holder de
região, nunca devolver a página ao pool). O guard acima é o cinto de
segurança: custa ~4 MB de memcpy/pass só no build de flavors e transforma a
corrupção silenciosa em erro ruidoso e recuperável.

## Diagnósticos incluídos no worktree (inertes sem env; não precisam ir ao PR)

- `GUFO_GAMMA_WATCH=1`: shadow-diff das gammas por sub-passo (sites
  `fin_entry/fin_comb_ffn/fin_moe/fin_comb_next/after_*`), dump de índice,
  bytes, geometria de ponteiros e da tabela draft (`src draft_ids=...`).
  Cuidado: o sync intra-pass da watch interfere com capture — rodar só para
  caçar birth, nunca para veredito de fix.
- `GUFO_PAGE_TRIP=1` + `src/core/hip/page_trip.hpp`: ledger handle→VA em
  todos os 7 sítios de hipMemMap do core (alias/region-fresh/region-plan/
  region-steal/arena/shared/lend/expert). **A flood de `site=shared` do run
  w44 foi falso-positivo do próprio ledger** (nunca removíamos entradas no
  unmap — reciclagem legítima parecia "re-mapped"). Agora o env também arma
  a política experimental no `PagePark::Park`: `RemapBarrier::Settle()` +
  `hipDeviceSynchronize()` antes de reusar slot sujo — A/B em andamento.

## Reprodução

`curl -N http://127.0.0.1:8642/v1/chat/completions --data @/tmp/replay_big1125.json`
(slot atomic030, cache ON, MTP ON, greedy; corpo 140 msgs + 61 tools).

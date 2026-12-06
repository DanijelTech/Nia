# ADR-0009 — Neaditivni invertibilni SCM, MCMC abdukcija in nelinearna občutljivost

- **Status:** sprejeto (Faza 3.7)
- **Datum:** 2026-12-06
- **Povezave:** `nia/causal/invertible.py`, `nia/causal/nonlinear.py`,
  `nia/causal/identification.py`, `tests/test_invertible.py`,
  `docs/adr/ADR-0003-nonlinear-scm.md`

## Kontekst

ADR-0003 je uvedel aditivno-šumni nelinearni SCM `X = f(parents) + U` in
odložil tri razširitve: splošni neaditivni SCM, invertibilne mehanizme in
polni Bayesian MCMC.  Vizija zahteva vzročni motor onkraj aditivnega šuma
(`docs/VISION.md` §4.2), načrt W2 pa to izrecno našteva kot naslednji korak.

Mnogi realni mehanizmi niso aditivni: multiplikativni šum, log-normalne
stopnje in nasičeni odzivi vstopajo v enačbo nelinearno.  Aditivni model jih
lahko aproksimira le z izgubo strukture, abdukcija pa ostane napačna.

## Odločitev

1. **Razred modelov.** `InvertibleSCM` predstavlja `X = f(parents, U)`, kjer je
   `f` monotona v `U` na deklariranem intervalu `u_bounds`.  Enačbe so
   serializirajoča `Expr` drevesa; `U` je rezervirano ime eksogenega šuma.
2. **Eksaktna abdukcija, kjer je mogoča.** Če so opazovana vsa vozlišča,
   `abduct_exact()` poišče `U` z bisekcijo (`scipy.optimize.brentq`) na
   `u_bounds`.  Če residual ne spremeni predznaka, abdukcija pošteno odpove
   namesto da bi vrnila ponarejeno vrednost.
3. **MCMC abdukcija pri delni evidenci.** `mcmc_abduction()` izvaja
   random-walk Metropolis-Hastings po vektorju `U` z Gaussovim priorjem in
   Gaussovim mehkim jedrom evidence.  Poroča sprejemno stopnjo in efektivno
   velikost vzorca (ESS) iz avtokorelacije; ESS ni skrita kakovostna oznaka.
4. **Kontrafaktuali.** Pri polni evidenci je kontrafaktual determinističen
   (abducirani `U` se potisne skozi mutiliran model).  Pri delni evidenci se
   uporabi MCMC posterior; šum interveniranih vozlišč se pred napovedjo
   odstrani, zato je `do(X = x)` eksakten tudi pri neaditivnem šumu.
5. **Nelinearna občutljivost.** `latent_confounder_sensitivity()` doda
   eksplicitno latentno vozlišče `C` z robovi `C → treatment` in `C → outcome`
   ter za mrežo jakosti `(δ, γ)` poroča opazovalni nagib, intervencijski
   učinek in njuno razliko (pristranskost).  To je nelinearni analog
   `linear_omitted_bias_bounds`, ne identifikacijska trditev.
6. **Fit.** `fit_invertible_scm(noise_kind="multiplicative")` oceni
   `log(X) = f(parents) + U` in vrne `X = exp(f(parents))·exp(U)`.  Zahteva
   strogo pozitivne opazke in odpove, če jih ni; `noise_kind="additive"`
   omogoča primerjavo obeh družin na istem vmesniku.

## Utemeljitev

- **Struktura pred aproksimacijo.** Multiplikativni šum ostane multiplikativen;
  model ne prisili aditivne oblike.
- **Poštena negotovost.** MCMC poroča sprejem in ESS; nizka ESS je vidna, ne
  skrita.  Polna evidenca vrne deterministični kontrafaktual, ne umetne
  porazdelitve.
- **Serializabilnost.** `to_dict()`/`from_dict()` ohranita graf, enačbe, šum in
  `u_bounds`.
- **Identifikacija ostane ločena.** Občutljivostna analiza kvantificira
  pristranskost, ne trdi, da je učinek identificiran.

## Posledice

**Pozitivne:**
- neaditivne intervencije in kontrafaktuali so izvedljivi in testirani;
- delna evidenca ima pravi posteriorni vzorec z ESS;
- nelinearna občutljivost je merljiva na mreži jakosti;
- ADR-0003 ostaja veljaven za aditivno družino; ADR-0009 jo razširja.

**Cena:**
- MCMC je počasnejši od importance samplinga in ni primeren za zelo velike
  grafe brez optimizacije;
- `u_bounds` mora zajeti relevantno območje šuma; zunaj njega abdukcija
  odpove;
- občutljivostna analiza je mrežna in ne poda analitične meje;
- multiplikativni fit zahteva pozitivne podatke.

## Alternativne možnosti

| Možnost | Odločitev | Razlog |
| --- | --- | --- |
| Ostati samo pri aditivnem šumu | zavrnjeno | Ne predstavi multiplikativnih in log-normalnih mehanizmov. |
| Splošni neinvertibilni SCM | odloženo | Zahteva splošno verjetnostno inferenco; invertibilni razred pokrije cilj. |
| Hamiltonov MCMC / NUTS | odloženo | Prevelika odvisnost in kompleksnost za ta korak. |
| Analitične meje občutljivosti za poljuben `f` | zavrnjeno | Ni splošne analitične oblike; mreža je poštena. |
| Deterministčni kontrafaktual tudi pri delni evidenci | zavrnjeno | To bi bila pogojna napoved, ne posterior. |

## Pregled

ADR se pregleda, ko MCMC postane ozko grlo, ko je potrebnih več latentnih
confounderjev hkrati, ali ko je treba neaditivni model vključiti v
raziskovalni krog in benchmark z znano referenčno resnico.

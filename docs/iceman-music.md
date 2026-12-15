# ICEMAN 2.0 – muzički DJ u Home Assistantu (dokumentacija)

Ažurirano: 2026-12-15 (uveče)

## Osnovna pravila
- Muzika ide isključivo na strimer (media_player.cambrige_strimer, pojačalo switch.pojacalo), osim ako korisnik izričito kaže drugačije.
- Turbo folk se nikada ne pušta: pravilo u HGA promptu plus automatizacija koja preskače pesmu čiji je izvođač na spisku.
- Liste se uvek prave; nikada jedna pesma u krug.
- Agent sam sastavlja listu pesama (ne traži gotove plejliste).

## Glasovne komande i skripte
| Komanda | Skripta | Šta radi |
|---|---|---|
| pusti muziku / radio | script.pusti_muziku | radio Nostalgija |
| žanr, raspoloženje, prilika (bilo koji žanr) | script.pusti_zanr | agent sam sastavi 15–25 pesama; mešano + ponavljanje |
| pusti <izvođač> | script.pusti_izvodjaca | red od pesama izvođača, mešano |
| pusti album <naziv> | script.pusti_album | album redom |
| pusti nešto slično | script.pusti_slicno | MA radio režim po uzoru |
| iznenadi me / iz moje biblioteke | script.pusti_iz_biblioteke | 25 nasumičnih pesama iz biblioteke |
| napravi plejlistu X | script.napravi_plejlistu | pravi TRAJNU plejlistu u Music Assistantu; agent je posle toga pušta (osim ako je rečeno da se samo sačuva) |
| dodaj u plejlistu X | script.dodaj_u_plejlistu | dodaje pesme u postojeću uređivanu plejlistu (nije u stalnim alatima agenta, vidi dole) |
| pusti plejlistu X | script.pusti_plejlistu | pušta plejlistu po imenu, mešano |
| (agent posle istraživanja) | script.dodaj_u_red | dodaje pesme na kraj reda koji svira |
| šta volim / po mom ukusu | script.muzicki_profil | vraća preskočene, odslušane i nedavno puštane |
| ugasi muziku | script.ugasi_muziku | gasi |
| uključi/isključi automatsku dopunu muzike | input_boolean.dj_rezim | prekidač dopune |

Interna skripta: script.ma_zabelezi (upis pesme u internu MA plejlistu; agent je ne koristi).

## Kako se bira pesma (pusti_zanr, dodaj_u_red, napravi_plejlistu, dodaj_u_plejlistu)
- Za svaku pesmu se u Music Assistantu traži „izvođač pesma" (do 8 rezultata, iz svih izvora: Deezer, YouTube Music Free i dr.).
- Uzima se rezultat u kome se poklapaju i izvođač i naslov. Prednost: studijska verzija; zatim live; zatim samo naslov.
- Odbacuju se karaoke, tribute, cover, instrumental, 8-bit, lullaby, ringtone, „made famous", „originally performed", „rendition", „in the style".
- Pesma koja se ne nađe se preskače (ne ubacuje se pogrešna).
- Duplikati u listi se uklanjaju.
- Skripte prihvataju listu pesama i u obliku {"pesme": [...]} (agent je ponekad tako šalje).
- Dijakritici se pri poređenju ignorišu.

## Automatizacije (ne koriste AI)
- Muzika - red za slušanje: meša i ponavlja. Dvaput je javila grešku „Invalid or unsupported command" (nije istraženo; muzika radi).
- Muzika - automatski dopuni red (DJ): kad ostane 10 pesama ili manje, dodaje slične (MA radio režim); radi kad je prekidač uključen.
- Muzika - profil ukusa: pesma odsvirana manje od 25 s ide u MA plejlistu „ICEMAN preskocene", a odsvirana 80% ili više u „ICEMAN odslusano". NE beleži dok traje pokretanje nove liste (skripte pusti_*), da zamena reda ne bi bila upisana kao preskok.
- Muzika - preskoci turbo folk: preskače pesmu čiji je izvođač na spisku (po imenu; spisak se proširuje u uslovu automatizacije). Još nije viđena da reaguje sama.

## Atmosfera i profil ukusa
- Za raspoloženje i prilike (opuštanje, večera, učenje, žurka, jutro) agent bira pesme po tempu, energiji, instrumentima i dobu, kao jednu celinu (uputstvo je u opisu skripte pusti_zanr).
- Kod otvorenih zahteva prvo čita script.muzicki_profil: izbegava izvođače koji se preskaču, naginje ka onima koji se slušaju do kraja.
- Nema analize zvuka; atmosfera se procenjuje po znanju modela. Spoljne oznake (Last.fm, MusicBrainz) nisu povezane.

## Pretraga neta
- Alat search_web (integracija Tools for Assist). Provajder: Tavily (besplatan plan, 1000 kredita mesečno, ključ unosi korisnik). Radi: agent odgovara sa izvorom.
- Za aktuelnu muziku agent pretražuje najviše jednom i odmah pušta listu (uputstvo u opisu skripte pusti_zanr). Ako pretražuje više puta, zna da zapne i javi „nisam uspeo da dovršim zahtev".
- Za poznate žanre agent ne pretražuje, već sastavlja listu sam.

## Pristup Music Assistantu
- HA poziva MA API preko rest_command.ma_api (configuration.yaml). Token je u secrets.yaml kao ma_token (upisao ga korisnik; menja se samo tamo).
- Rezervna kopija konfiguracije: configuration.yaml.bak_pre_ma_20261215.
- Izvori u MA: Deezer, YouTube Music Free, Plex, Radio Browser, Ambient Sounds.

## HGA izmene
- Prompt, odeljak 17: rutiranje, zabrana turbo folka, istraživanje žanra preko search_web, plejliste.
- Stalni alati agenta (tool_inclusions): HGA poštuje najviše 16, pa je lista ograničena na 16, muzika prva: pusti_zanr, pusti_izvodjaca, pusti_album, pusti_slicno, pusti_iz_biblioteke, napravi_plejlistu, pusti_plejlistu, dodaj_u_red, muzicki_profil, search_web, GetLiveContext, HassTurnOn, HassTurnOff, HassLightSet, HassClimateSetTemperature, ha_call_service. Izbačeni iz stalnih: dodaj_u_plejlistu, ovlaživač (HassHumidifierMode/Setpoint) i ha_call_tool. Ranije je pusti_zanr bio van tih 16, pa je agent ponekad javljao da nema alat za muziku.
- Zakrpa conversation.py (_music_play_for_llm): rečenice „pusti …" obrađuje agent, ne ugrađeni modul. Rezervna kopija conversation.py.bak_pre_music_patch_20261215. Posle nadogradnje HGA zakrpu treba ponoviti.

## Testirano
- Preko agenta (glasom ili tekstom): opuštajuća muzika, funk, tuvansko grleno pevanje, balkanski elektro sving, etno džez, pop hitovi uz pretragu neta, pravljenje plejliste.
- Direktno (skripte): izbor originalnih verzija, dedupe, napravi/dodaj/pusti plejlistu, dodaj_u_red, profil, beleženje preskakanja, glasovni prekidač dopune, odbijanje turbo folka.

## Nije moguće, nije urađeno ili nije potvrđeno
- Analiza zvuka (nema).
- Tražene pesme se često ne nađu (strogi uslov izvođač + naslov; nije istraženo da li se gube zbog zapisa „feat." ili ih nema u izvorima); lista zato može biti kraća od tražene.
- Dopuna reda ne zna za turbo folk ni profil (samo automatika za preskakanje hvata turbo folk).
- Agent nekad zapne kad pretražuje net više puta.
- Gemini embedding (besplatna kvota) je za danas potrošena; pretraga alata po ključnim rečima radi lošije (muzički alati su stalni, pa ne smeta).
- dodaj_u_plejlistu nije među stalnim alatima; glasom možda neće biti pozvana.
- Spisak turbo folk izvođača je ručni; novi izvođač koji nije na spisku može da prođe.
- Svih 15 testova iz specifikacije nije odrađeno.
- Rezervni model ako se potroši dnevna kvota nije podešen (HGA podržava listu rezervnih provajdera; traži API ključ).
- prefer_local_intents je isključen.

## Bezbednosne napomene
- Opcije aplikacije Advanced SSH & Web Terminal sadrže lozinku u običnom tekstu; preporuka je da se promeni.
- MA token i Tavily ključ menjaju se samo kod korisnika (secrets.yaml i podešavanja integracije).

## Instalacija preko HACS-a (paket)

Sve skripte, automatizacije i rest_command za muziku su u jednom fajlu:
`custom_components/home_generative_agent/packages/iceman_music.yaml`.
HACS ga menja pri svakom ažuriranju HGA-a, posle restarta HA sve radi.

Jednokratno u configuration.yaml:

    homeassistant:
      packages:
        iceman_music: !include custom_components/home_generative_agent/packages/iceman_music.yaml

Potrebno jednom: `ma_token: "Bearer <token>"` u secrets.yaml (token se nikad ne stavlja u repo),
pomoćnik `input_boolean.dj_rezim` (Podešavanja, Pomoćnici, Prekidač),
i u HGA opcijama uključeni alati pusti_zanr, pusti_izvodjaca, pusti_album, pusti_slicno,
pusti_iz_biblioteke, napravi_plejlistu, pusti_plejlistu, dodaj_u_red, muzicki_profil i search_web (max 16).
Ako su iste skripte već napravljene u uređivaču, prvo ih obriši da se id ne udvostruče.
Adresa MA (192.168.1.11:8095) i config_entry id su iz ove instalacije.

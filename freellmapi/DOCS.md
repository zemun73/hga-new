# FreeLLMAPI za HGA

Ovaj app pokrece FreeLLMAPI i daje jednu OpenAI-kompatibilnu adresu
`http://IP_HA:3001/v1`. HGA je koristi kao AI provajder.

## Prvo podesavanje (radi korisnik)

1. Pokreni app, otvori `http://IP_HA:3001`.
2. Pri prvom pokretanju kod za podesavanje je u logu app-a. Napravi nalog
   (email i lozinku upisujes ti, nikada ne idu u repozitorijum).
3. U "Keys" dodaj sopstvene besplatne API kljuceve (Google AI Studio, Groq,
   Cerebras, OpenRouter...). Kljuceve upisujes samo ti u tabli.
4. Na stranici "Keys" kopiraj objedinjeni kljuc `freellmapi-...`.

## Veza sa HGA

U HGA dodaj OpenAI-kompatibilnog provajdera:
adresa `http://IP_HA:3001/v1`, kljuc `freellmapi-...`, model `auto`.

## Privatnost

Upiti idu besplatnim provajderima koje ti ukljucis; njihovi besplatni
paketi mogu da zadrze podatke. Ukljuci samo provajdere kojima verujes.
Kamere i osetljiv sadrzaj ne salji ovim putem.

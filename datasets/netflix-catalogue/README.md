# Netflix catalogue - what the public snapshot says

Dataset: [shivamb/netflix-shows](https://www.kaggle.com/datasets/shivamb/netflix-shows),
8,807 titles with type, country, date added, rating, duration and genres.

**Read the caveat first:** this snapshot stops in 2021. Everything below
describes the catalogue up to that date, not Netflix today. Numbers like
"additions fell in 2021" are an artefact of where the data ends.

![Titles added per year and movie length](netflix_catalogue.png)

## What the data says

- **Movies dominate the shelf, not the schedule:** 69.6% of titles are movies,
  30.4% TV shows. The median movie is 98 minutes; the median TV show is one
  season.
- **Growth peaked in 2019:** 2,016 titles added that year (1,424 movies, 592
  shows), up from 402 in 2016. Additions fell in 2020 and again in 2021, which
  is where the snapshot ends.
- **The catalogue is heavily American, but not only:** the United States
  accounts for 3,211 titles, India 1,008, the United Kingdom 628, Canada 271,
  Japan 259, South Korea 211. Country is missing for 831 titles, which is 9% of
  the file and worth knowing before quoting any country share.
- **Among titles added from 2019 on, the US share is 37.4%**, India 9.4%,
  Japan 3.2%. The catalogue added in the last years of the snapshot is more
  international than the catalogue as a whole.
- **Genres are tagged in layers, not one per title:** "International Movies"
  appears on 2,752 titles and "Dramas" on 2,427, and a title carries several
  tags, so these do not add up to a share of the catalogue.

## Method

`analysis.py` parses `date_added`, takes the first country listed when a title
has several, extracts minutes from the movie duration string and seasons from
the TV one, and explodes the genre list. One chart: additions per year split by
type, and the distribution of movie lengths.

Two things to keep in mind when reading it: 9% of rows have no country, and the
last year in the file is incomplete by definition.

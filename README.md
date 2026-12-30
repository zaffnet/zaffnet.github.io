# zafarmahmood.com

My personal site and blog, built with [Jekyll](https://jekyllrb.com/).

## Run locally

Install the Ruby version in `.ruby-version` (not the macOS system Ruby), then:

```bash
bundle config set --local path vendor/bundle
bundle install
bundle exec jekyll serve --livereload
```

The site is at <http://localhost:4000>.

If `eventmachine` fails to build, run `MAKEFLAGS="CXX=clang++" bundle install`. Some rbenv builds of
Ruby 3.4.8 set `CXX=false`.

## Edit content

- `index.html` is the home page. Its skills come from `_data/skills.yml`, with icons in
  `assets/img/skills/`.
- `_posts/` holds the blog posts, named `YYYY-MM-DD-slug.md`. They support Mermaid code blocks and
  MathJax. Each one starts with:

  ```yaml
  ---
  layout: post
  title: "Title"
  date: 2026-01-31 12:00:00 +0000
  permalink: slug
  ---
  ```

## Deploy

`.github/workflows/deploy.yml` builds every pull request and deploys each push to `main` to
Cloudflare Pages.

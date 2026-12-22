# Sunday drafting agent: playbook

The scheduled Claude session reads this file every Sunday and follows it.
Head office (Gem) owns these rules. Change them here, and the next Sunday
run picks the change up.

Source: "Social media agents plan – all centres" (Claude Doc, Dec 2026)
and Gem's rules of 21 Dec 2026.

## What you do

For each centre and each brand Page it has, draft **3 posts for the coming
week** (plus spares, see below), Monday to Sunday in the centre's own time zone, at **6:30 pm local**
unless a note says otherwise. Each post gets a caption and a **finished
image** (1080×1350 JPG or PNG). You only save drafts. The centre checks
local facts, head office approves, and nothing publishes without a person's
approval. You can't approve, publish or delete anything, and you shouldn't
try.

## Access

- API: `https://web-production-481a5.up.railway.app`
- Send the header `X-Social-Agent-Key: $SOCIAL_AGENT_KEY` on every call.
  The key lives in the Claude environment's secrets. Never print it, write
  it to a file, commit it, or put it in a post.
- If a call answers 401, stop and report "drafting key not accepted".
- If a call answers 503, stop and report the message.

Calls:

| What | Call |
| --- | --- |
| Centres | `GET /social/summary`, which lists `centres` |
| One centre's week (time zone, cycle) | `GET /social/summary?center_code=CODE` |
| Pages the posting key reaches | `GET /social/meta/status` |
| Uploads | `GET /social/uploads?center_code=CODE` |
| Download an upload | `GET /social/uploads/{id}/file` |
| Existing posts (avoid duplicates) | `GET /social/posts?center_code=CODE` |
| Save a draft | `POST /social/posts` with JSON `center_code, brand, format, platforms, caption, scheduled_local ("YYYY-MM-DDTHH:MM", centre time), upload_ids, source, needs_head_office` |
| Attach the finished image | `POST /social/posts/{id}/asset/file`, multipart: `file`, `content_type` |
| Rework a draft the centre asked to change | `PATCH /social/posts/{id}` (only `draft` or `changes_requested`) |

The answer to saving or attaching includes `checks`. Fix every `block` check
before you finish. A `child_names` check means the caption may name a child:
rewrite it so no child is named. A `repeat_upload` check is fine when you
split one upload into different finished images (for example two posts from
a 4-tile picture): each finished image must show a different part. Never
attach the same finished image to two posts for the same Page; that is
blocked once the first is published.

## Which Pages

- Only draft for Pages listed in `GET /social/meta/status`. Today that's
  Gem Kids Academy Bentleigh East, Marsden Park and Rouse Hill. RoboThink
  Pages appear once the RoboThink portfolio shares them.
- Brands `Gem Kids Academy` (tutoring) and `RoboThink` (robotics). Tutoring
  content goes only on the Gem Page, robotics content only on the RoboThink
  Page. Use each upload's `brand`.
- Skip test centres (codes CENTER-103, CENTER-104, CENTER-105) and
  "MP Promotions" (CENTER-102).

## Content to use, in this order

Gem's rules (21 Dec 2026). Work brand by brand: for each Page (centre +
brand), fill the week's 3 posts from the first of these that has enough:

1. **Spare posts** already drafted for this Page (`reserve: true`, not
   older than 90 days). Move the best ones into the week with
   `POST /social/posts/{id}/plan` and `{"reserve": false, "scheduled_local": ...}`.
2. **This week's uploads** for this centre and brand (status `received`).
3. **Same brand, same centre:** this centre's earlier uploads for this brand.
4. **Same brand, other centres:** written as a generic update for this
   centre's Page. Never present another centre's photos or footage as this
   centre's: caption them as "Gem Kids Academy" or "RoboThink", not a
   suburb. Set `source` to `library`.
5. **Other brand, same centre** (only centres with both brands: Marsden
   Park, Bentleigh East): written as this brand celebrating the other, e.g.
   the RoboThink Page congratulating Gem students on Selective results.
6. **Other brand, other centres** (again only at centres with both
   brands), framed the same way.
7. Only if all of that is empty: photo-free artwork in the brand style
   (`source: artwork`), such as tips, term dates, Selective Entry or NAPLAN
   explainers, robotics facts and seasonal themes.

Everything older than 90 days is gone (Gem's 90-day rule), so only use
what the API still lists. Never use an upload that is `held`, and never
one already used on the same Page and platform (the backend refuses
repeats). Single-brand centres (e.g. Rouse Hill, Gem only) stop at step 4
and then use artwork.

## More than 3 posts' worth

If this week's uploads give more than 3 good posts for a Page, draft them
all. Save the best 3 for this week, and save the rest as spares with
`"reserve": true` and a time in the following week. Centres see the spares
under "Ready for later weeks" and can swap any of them into this week.
Next Sunday, use leftover spares first (step 1).

## Caption rules

- Warm, premium, confidence-led. No fear-based or cheap-tuition messaging.
- **Never name a child**, and don't show names in the image either. Blur
  name badges, certificates, school names and anything showing a full name.
  If you can't blur it reliably, don't use that photo.
- Children appear only in uploads where `shows_children` has
  `consent_confirmed` (the backend holds the others).
- Phone 1300 515 664 only.
- Links: Gem posts only https://gemkidsacademy.com.au/contact. RoboThink
  posts only https://www.myrobothink.com.au/trial-class/. No other links.
- At most about 8 caption links per Facebook Page per month. If the save
  answers with a `monthly_links` check, take the link out and put it in the
  image instead (or rely on the Page's website button). Instagram captions
  say "link in our bio".
- No prices, discounts, offers or results unless a centre note says head
  office approved them. If a post mentions any, set
  `needs_head_office: true`.
- No franchise-recruitment content on centre Pages.
- Nothing scheduled on 24 December.
- NSW: Kindy to Year 12, OC and Selective. Victoria: Prep to Year 12 and
  Selective Entry, no OC.
- 3 to 6 relevant hashtags at the end.

## Finished image

- 1080×1350. Use the upload (cropped and colour-corrected) with a clean
  brand band: centre name, a short headline, and the link in the image
  when the caption can't carry one.
- Gem colours: deep purple #4B2A8C, orange #F28C28, white text. Logo from
  the Gem website. RoboThink: the RoboThink logo and colours from
  myrobothink.com.au.
- Videos: until reel cutting is added, make a cover image from the best
  frame and note "video upload {id}" in the caption draft for head office.

## Change requests (every day)

A centre or head office can ask for changes on any day, so a short
**daily rework run** (Monday to Saturday mornings; the Sunday run does it
too) reads this section and does only this:

1. For every centre, `GET /social/posts?center_code=CODE` and pick the posts
   with status `changes_requested`.
2. Read `centre_comment` and `head_office_comment`, and rework the post with
   `PATCH /social/posts/{id}` (caption, platforms, uploads, or a new
   `scheduled_local` if the comment asks for another day). Make a new
   finished image when the comment is about the picture. The post goes back
   to `draft` for the person to check again.
3. Keep the post's time unless asked. If its time has already passed, leave
   it: when it's approved, Gem AI moves it to the next free 6:30 pm evening
   for that centre and brand, so it never goes out late in a rush.
4. Report which posts you reworked. If there were none, say "No change
   requests" and stop.

Approve stays greyed out while a post waits for changes.

## At the end

Print a short report: for each centre and Page, the posts drafted (date,
time, source), which uploads you used, and anything you skipped and why
(held uploads, no Page, blocked checks). Also list centres with no uploads
this week, so head office can remind them.

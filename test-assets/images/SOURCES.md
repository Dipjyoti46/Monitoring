# Test image sources

960 px-wide thumbnails from Wikimedia Commons, used only for local model testing and for the
fake webcam in the browser tests. They are not real exam-webcam frames, so always confirm results
on real webcam captures too.

## People and phones (general detection: person, cell phone)

| File | Ground truth | Source | Licence | Author |
| --- | --- | --- | --- | --- |
| `phone-in-hand-webcam.jpg` | 1 person facing the camera at a desk, looking down, **phone in her left hand** (image right, wristwatch side), right hand on a tablet | [CSIRO ScienceImage 2102](https://commons.wikimedia.org/wiki/File:CSIRO_ScienceImage_2102_A_woman_seated_at_a_desk_using_mobile_devices.jpg) | CC BY 3.0 | CSIRO |
| `phone-in-hand-desk.jpg` | 1 person at a laptop, **phone in both hands** | [Woman using smartphone while working at home](https://commons.wikimedia.org/wiki/File:Woman_using_smartphone_while_working_at_home_with_laptop_and_breakfast_on_the_desk.jpg) | CC BY 2.0 | Shixart1985 |
| `phone-hand-closeup.jpg` | **Phone in hand**, close-up; person seen from behind | [Man with smartphone and laptop (Unsplash)](https://commons.wikimedia.org/wiki/File:Man_with_smartphone_and_laptop_(Unsplash).jpg) | CC0 | Alejandro Escamilla |
| `phone-on-desk.jpg` | **Phone on desk**, laptop, glasses; no person | [White work table with notes, smartphone and laptop (Unsplash)](https://commons.wikimedia.org/wiki/File:White_work_table_with_notes,_smartphone_and_laptop_(Unsplash).jpg) | CC0 | JESHOOTS.COM |
| `two-people-phones-desk.jpg` | **2 people** in the background (from behind), **2 phones** and 2 headphones on the table, laptops | [Couple working at home (Unsplash)](https://commons.wikimedia.org/wiki/File:Couple_working_at_home_(Unsplash).jpg) | CC0 | Crew |

## Headphones and earphones (for the custom accessory model, Phase 4)

| File | Ground truth | Source | Licence | Author |
| --- | --- | --- | --- | --- |
| `headphones-on-ears.jpg` | Over-ear headphones **worn on the ears**, partly covered by hair | [Woman enjoys listening to vinyl records](https://commons.wikimedia.org/wiki/File:Woman_enjoys_listening_to_vinyl_records.jpg) | CC BY 2.0 | Shixart1985 |
| `headphones-around-neck.jpg` | Over-ear headphones **around the neck**, not on the ears | [Man with red headphones (Unsplash)](https://commons.wikimedia.org/wiki/File:Man_with_red_headphones_(Unsplash).jpg) | CC0 | Andre Hunter |
| `wired-earphones-frontal.jpg` | Wired in-ear earphones (white cable), frontal face | [Stockholm man with headphones (Unsplash)](https://commons.wikimedia.org/wiki/File:Stockholm_man_with_headphones_(Unsplash).jpg) | CC0 | Yingchou Han |
| `wired-earphones-side.jpg` | Wired in-ear earphones (black), side view | [Manga reader on the train](https://commons.wikimedia.org/wiki/File:Manga_reader_on_the_train_(485007375).jpg) | CC BY-SA 2.0 | Gavin Anderson |
| `no-accessory.jpg` | No headphones or earphones, frontal portrait | [Smirking man](https://commons.wikimedia.org/wiki/File:Smirking_man.jpg) | CC BY-SA 4.0 | AliveFreeHappy |

## Composite scenes (made from the photos above)

Built by `cd frontend && node e2e/make-test-scenes.mjs`; the licences and authors of the source
photos apply.

| File | Ground truth | Made from |
| --- | --- | --- |
| `face-on-phone.jpg` | 1 real person; beside him, a **phone held up whose screen shows another face** (not a person in the room). YOLO does not detect the phone; it puts a weak "person" box (0.42–0.53) around it. | `no-accessory.jpg` (person), `phone-on-desk.jpg` (phone), `headphones-on-ears.jpg` (face on the screen) |

Not covered yet: wireless earbuds being worn; more than two people; poor lighting; a real video
replayed on a phone or monitor (needs a video test asset).

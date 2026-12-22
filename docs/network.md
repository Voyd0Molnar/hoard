[← HOARD](../README.md)

# What goes over the network

Nothing until you search, with one exception: at the start HOARD fetches the
suggestions' previews that are gone from the cache, from the chosen sites.

- **Find new** and **Look on the sites** search the ticked sites for tags - your
  most typical ones, tags near them, or the tag or description's tags you
  asked about - and download previews. With no site ticked nothing is asked.
- **Danbooru** is also asked how common those tags are and which tags go with
  them, whichever sites are ticked (but at least one); it stands in for all.
- **Save** and **Copy** download the original from the site.
- **The CLIP add-on** downloads its model and vocabulary once, after asking.

Requests say `hoard/<version>` and nothing about you, unless you gave a site
an account, a cookie or a user agent of its own. A cookie goes to that site's
own servers alone, and neither it nor a key sent as a header follows a
redirect to another server. Only http(s) addresses are read. An account's key
is kept as text in `~/.config/hoard/custom_sources.json`, readable by you alone.

A Python plugin is a program you chose to run, with your rights.

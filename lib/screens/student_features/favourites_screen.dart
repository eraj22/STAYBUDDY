import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:url_launcher/url_launcher.dart';

import '../../api.dart';
import '../../config.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import '../hostel_detail_screen.dart';
import 'compare_screen.dart';
import 'hostel_card.dart';

/// UC8: saved hostels with notes, custom lists, moving between lists,
/// sharing a list with parents and removing favourites.
class FavouritesScreen extends StatefulWidget {
  const FavouritesScreen({super.key});

  @override
  State<FavouritesScreen> createState() => _FavouritesScreenState();
}

class _FavouritesScreenState extends State<FavouritesScreen> {
  final _api = Api();
  final _key = GlobalKey<AsyncViewState<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>>();
  int? _listFilter; // null = all
  final Set<int> _compare = {};

  Future<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)> _load() async {
    final results = await Future.wait([
      _api.getFavourites().then((rows) => rows.whereType<Map>().map((e) => Map<String, dynamic>.from(e)).toList()),
      _api.favouriteLists(),
    ]);
    await FavouriteStore.instance.load(force: true);
    return (results[0], results[1]);
  }

  void _reload() => _key.currentState?.reload();

  Future<void> _editNote(Map<String, dynamic> fav) async {
    final note = await promptText(context, title: 'Note', hint: 'e.g. Visit on Saturday, ask about AC', initial: fav['note']?.toString(), required: false);
    if (note == null || !mounted) return;
    final ok = await runAction(context, () => _api.updateFavouriteNote(asInt(fav['favorite_id'])!, note), success: 'Note saved');
    if (ok) _reload();
  }

  Future<void> _remove(Map<String, dynamic> fav) async {
    final ok = await runAction(context, () => _api.removeFavourite(asInt(fav['hostel_id'])!), success: 'Removed from favourites');
    if (ok) _reload();
  }

  Future<void> _newList() async {
    final name = await promptText(context, title: 'New list', hint: 'e.g. Near campus, Budget options', maxLines: 1, confirm: 'Create');
    if (name == null || !mounted) return;
    final ok = await runAction(context, () => _api.createFavouriteList(name), success: 'List created');
    if (ok) _reload();
  }

  Future<void> _moveToList(Map<String, dynamic> fav, List<Map<String, dynamic>> lists) async {
    final favId = asInt(fav['favorite_id'])!;
    final currentLists = lists.where((l) => _api.listOf(l['items']).any((i) => asInt(i['favorite_id']) == favId)).map((l) => asInt(l['id'])).toSet();
    final chosen = await showModalBottomSheet<int>(
      context: context,
      backgroundColor: FX.sheet,
      builder: (ctx) => ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(12),
        children: [
          Padding(padding: const EdgeInsets.all(8), child: Text('Move "${fav['name']}" to…', style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800))),
          ...lists.map((l) => ListTile(
                leading: Icon(currentLists.contains(asInt(l['id'])) ? Icons.check_circle_rounded : Icons.folder_outlined, color: FX.accent),
                title: Text('${l['name']}'),
                onTap: () => Navigator.pop(ctx, asInt(l['id'])),
              )),
          ListTile(leading: const Icon(Icons.create_new_folder_outlined), title: const Text('Create a new list'), onTap: () => Navigator.pop(ctx, -1)),
        ],
      ),
    );
    if (chosen == null || !mounted) return;
    var target = chosen;
    if (chosen == -1) {
      final name = await promptText(context, title: 'New list', maxLines: 1, confirm: 'Create');
      if (name == null || !mounted) return;
      try {
        target = asInt((await _api.createFavouriteList(name))['id'])!;
      } catch (e) {
        if (mounted) showSnack(context, errorText(e), error: true);
        return;
      }
    }
    if (!mounted) return;
    final ok = await runAction(context, () async {
      // Moving removes it from the other lists, so each hostel lives in one list.
      for (final listId in currentLists.whereType<int>()) {
        if (listId != target) await _api.removeFromFavouriteList(listId, favId);
      }
      if (!currentLists.contains(target)) await _api.addToFavouriteList(target, favId);
    }, success: 'Moved');
    if (ok) _reload();
  }

  Future<void> _share(Map<String, dynamic> list) async {
    final days = await showDialog<int>(
      context: context,
      builder: (ctx) => SimpleDialog(
        title: Text('Share "${list['name']}" with parents'),
        children: [1, 7, 30]
            .map((d) => SimpleDialogOption(onPressed: () => Navigator.pop(ctx, d), child: Text('Link valid for $d day${d == 1 ? '' : 's'}')))
            .toList(),
      ),
    );
    if (days == null || !mounted) return;
    try {
      final share = await _api.shareFavouriteList(asInt(list['id'])!, durationDays: days);
      final token = share['share_token']?.toString() ?? '';
      final url = '${AppConfig.baseUrl}/api/public/favorite-shares/$token';
      final message = 'I saved these hostels on StayBuddy — "${list['name']}". Have a look and leave comments: $url';
      if (!mounted) return;
      await showDialog(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('Share link ready'),
          content: SelectableText(url),
          actions: [
            TextButton(
              onPressed: () async {
                await Clipboard.setData(ClipboardData(text: message));
                if (ctx.mounted) Navigator.pop(ctx);
                if (mounted) showSnack(context, 'Link copied');
              },
              child: const Text('Copy'),
            ),
            TextButton(
              onPressed: () => launchUrl(Uri.parse('https://wa.me/?text=${Uri.encodeComponent(message)}'), mode: LaunchMode.externalApplication),
              child: const Text('WhatsApp'),
            ),
            TextButton(
              onPressed: () => launchUrl(Uri.parse('mailto:?subject=${Uri.encodeComponent('My StayBuddy hostel shortlist')}&body=${Uri.encodeComponent(message)}')),
              child: const Text('Email'),
            ),
          ],
        ),
      );
    } catch (e) {
      if (mounted) showSnack(context, errorText(e), error: true);
    }
  }

  @override
  Widget build(BuildContext context) {
    return FeatureScaffold(
      title: 'My favourites',
      actions: [IconButton(tooltip: 'New list', onPressed: _newList, icon: const Icon(Icons.create_new_folder_outlined))],
      floatingActionButton: _compare.length >= 2
          ? FloatingActionButton.extended(
              backgroundColor: FX.button,
              foregroundColor: Colors.white,
              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => CompareScreen(hostelIds: _compare.toList()))),
              icon: const Icon(Icons.compare_arrows_rounded),
              label: Text('Compare (${_compare.length})'),
            )
          : null,
      body: AsyncView<(List<Map<String, dynamic>>, List<Map<String, dynamic>>)>(
        key: _key,
        loader: _load,
        builder: (context, data, reload) {
          final (favs, lists) = data;
          final listItemIds = <int, Set<int>>{
            for (final l in lists) asInt(l['id'])!: _api.listOf(l['items']).map((i) => asInt(i['favorite_id'])).whereType<int>().toSet(),
          };
          final visible = _listFilter == null ? favs : favs.where((f) => listItemIds[_listFilter]?.contains(asInt(f['favorite_id'])) ?? false).toList();
          return ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 90),
            physics: const AlwaysScrollableScrollPhysics(),
            children: [
              SizedBox(
                height: 46,
                child: ListView(
                  scrollDirection: Axis.horizontal,
                  children: [
                    Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ChoiceChip(label: Text('All (${favs.length})'), selected: _listFilter == null, onSelected: (_) => setState(() => _listFilter = null)),
                    ),
                    ...lists.map((l) => Padding(
                          padding: const EdgeInsets.only(right: 8),
                          child: ChoiceChip(
                            label: Text('${l['name']} (${listItemIds[asInt(l['id'])]?.length ?? 0})'),
                            selected: _listFilter == asInt(l['id']),
                            onSelected: (_) => setState(() => _listFilter = asInt(l['id'])),
                          ),
                        )),
                    ActionChip(avatar: const Icon(Icons.add, size: 16), label: const Text('New list'), onPressed: _newList),
                  ],
                ),
              ),
              if (_listFilter != null)
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton.icon(
                    onPressed: () => _share(lists.firstWhere((l) => asInt(l['id']) == _listFilter)),
                    icon: const Icon(Icons.share_rounded, size: 18),
                    label: const Text('Share this list with parents'),
                  ),
                ),
              if (visible.isEmpty)
                const EmptyState(icon: Icons.favorite_border_rounded, title: 'No favourites here', message: 'Tap the heart on any hostel to save it.'),
              ...visible.map((f) {
                final hostelId = asInt(f['hostel_id'])!;
                final inLists = lists.where((l) => listItemIds[asInt(l['id'])]?.contains(asInt(f['favorite_id'])) ?? false).map((l) => l['name']).join(', ');
                return HostelResultCard(
                  hostel: {...f, 'id': hostelId},
                  isFavourite: true,
                  selectedForCompare: _compare.contains(hostelId),
                  onCompareChanged: (v) => setState(() {
                    if (!v) {
                      _compare.remove(hostelId);
                    } else if (_compare.length < 3) {
                      _compare.add(hostelId);
                    }
                  }),
                  onOpen: () => Navigator.push(context, MaterialPageRoute(builder: (_) => HostelDetailScreen(id: hostelId))).then((_) => _reload()),
                  onToggleFavourite: () => _remove(f),
                  footer: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                    if ((f['note'] ?? '').toString().isNotEmpty)
                      Container(
                        width: double.infinity,
                        margin: const EdgeInsets.only(top: 4),
                        padding: const EdgeInsets.all(10),
                        decoration: BoxDecoration(color: FX.warnTint, borderRadius: BorderRadius.circular(10)),
                        child: Text('📝 ${f['note']}', style: GoogleFonts.dmSans(fontSize: 12.5)),
                      ),
                    if (inLists.isNotEmpty) Text('In: $inLists', style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
                    Text('Saved ${fmtDate(f['created_at'])}${f['price_snapshot'] != null ? ' at PKR ${f['price_snapshot']}' : ''}',
                        style: GoogleFonts.dmSans(fontSize: 11.5, color: FX.muted)),
                    Wrap(spacing: 4, children: [
                      TextButton.icon(onPressed: () => _editNote(f), icon: const Icon(Icons.edit_note_rounded, size: 18), label: const Text('Note')),
                      TextButton.icon(onPressed: () => _moveToList(f, lists), icon: const Icon(Icons.drive_file_move_outline, size: 18), label: const Text('Move to list')),
                      TextButton.icon(
                        onPressed: () => _remove(f),
                        style: TextButton.styleFrom(foregroundColor: FX.danger),
                        icon: const Icon(Icons.delete_outline, size: 18),
                        label: const Text('Remove'),
                      ),
                    ]),
                  ]),
                );
              }),
            ],
          );
        },
      ),
    );
  }
}

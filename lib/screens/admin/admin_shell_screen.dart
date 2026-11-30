import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../routes.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'admin_registrations_screen.dart';
import 'admin_registration_review_screen.dart';
import 'admin_support_screens.dart';

/// Admin portal home: dashboard plus navigation to registrations and support.
class AdminShellScreen extends StatefulWidget {
  const AdminShellScreen({super.key});

  @override
  State<AdminShellScreen> createState() => _AdminShellScreenState();
}

class _AdminShellScreenState extends State<AdminShellScreen> {
  int _index = 0;

  Future<void> _logout() async {
    try {
      await Api().logout();
    } catch (_) {}
    await AuthStore.clear();
    if (!mounted) return;
    Navigator.pushNamedAndRemoveUntil(context, Routes.role, (_) => false);
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      AdminDashboardView(onOpenTab: (i) => setState(() => _index = i)),
      const AdminRegistrationsView(),
      const AdminEscalationsView(),
      const AdminReportsView(),
    ];
    const titles = ['Admin Dashboard', 'Hostel Registrations', 'Chat Escalations', 'Message Reports'];
    return FeatureBackdrop(
      child: SafeArea(
        child: Column(children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 10, 10, 4),
            child: Row(children: [
              const Icon(Icons.admin_panel_settings_rounded, color: FX.accent),
              const SizedBox(width: 10),
              Expanded(child: Text(titles[_index], style: GoogleFonts.dmSans(fontSize: 17, fontWeight: FontWeight.w800, color: FX.text))),
              IconButton(tooltip: 'Log out', onPressed: _logout, icon: const Icon(Icons.logout_rounded, color: Colors.white)),
            ]),
          ),
          Expanded(
            child: Align(
              alignment: Alignment.topCenter,
              child: ConstrainedBox(constraints: const BoxConstraints(maxWidth: 900), child: IndexedStack(index: _index, children: pages)),
            ),
          ),
        ]),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        backgroundColor: const Color(0xF2002625),
        indicatorColor: FX.accent.withValues(alpha: 0.2),
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.dashboard_outlined), selectedIcon: Icon(Icons.dashboard_rounded), label: 'Dashboard'),
          NavigationDestination(icon: Icon(Icons.fact_check_outlined), selectedIcon: Icon(Icons.fact_check_rounded), label: 'Verify'),
          NavigationDestination(icon: Icon(Icons.support_agent_outlined), selectedIcon: Icon(Icons.support_agent_rounded), label: 'Escalations'),
          NavigationDestination(icon: Icon(Icons.flag_outlined), selectedIcon: Icon(Icons.flag_rounded), label: 'Reports'),
        ],
      ),
    );
  }
}

class AdminDashboardView extends StatelessWidget {
  final ValueChanged<int> onOpenTab;
  const AdminDashboardView({super.key, required this.onOpenTab});

  @override
  Widget build(BuildContext context) {
    return AsyncView<Map<String, dynamic>>(
      loader: () => Api().adminDashboard(),
      builder: (context, data, reload) {
        final m = Map<String, dynamic>.from(data['metrics'] as Map? ?? {});
        final pending = Api().listOf(data['oldest_pending']);
        final roles = Api().listOf(data['users_by_role']);
        String v(String k) => (m[k] ?? 0).toString();
        final tiles = [
          StatTile(label: 'Pending registrations', value: v('pending_registrations'), icon: Icons.pending_actions_rounded, color: FX.warn, onTap: () => onOpenTab(1)),
          StatTile(label: 'Active hostels', value: v('active_hostels'), icon: Icons.apartment_rounded),
          StatTile(label: 'Open complaints', value: v('open_complaints'), icon: Icons.report_problem_rounded, color: FX.orange),
          StatTile(label: 'Open emergencies', value: v('open_emergencies'), icon: Icons.emergency_rounded, color: FX.danger),
          StatTile(label: 'New users (24h)', value: v('new_users_24h'), icon: Icons.person_add_alt_1_rounded, color: FX.button),
          StatTile(label: 'New bookings (24h)', value: v('new_bookings_24h'), icon: Icons.event_available_rounded, color: FX.ok),
          StatTile(label: 'Chat escalations', value: v('open_chat_escalations'), icon: Icons.support_agent_rounded, onTap: () => onOpenTab(2)),
          StatTile(label: 'Message reports', value: v('open_message_reports'), icon: Icons.flag_rounded, onTap: () => onOpenTab(3)),
        ];
        return ListView(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 24),
          physics: const AlwaysScrollableScrollPhysics(),
          children: [
            LayoutBuilder(builder: (context, c) {
              final cols = c.maxWidth > 900 ? 4 : (c.maxWidth > 560 ? 3 : 2);
              final w = (c.maxWidth - (cols - 1) * 10) / cols;
              return Wrap(spacing: 10, children: tiles.map((t) => SizedBox(width: w, child: t)).toList());
            }),
            SectionTitle('Oldest pending verifications', trailing: TextButton(onPressed: () => onOpenTab(1), child: const Text('View all'))),
            if (pending.isEmpty)
              const FeatureCard(child: Text('No hostels are waiting for verification.'))
            else
              ...pending.map((a) => FeatureCard(
                    onTap: () async {
                      await Navigator.push(context, MaterialPageRoute(builder: (_) => AdminRegistrationReviewScreen(applicationId: asInt(a['id'])!)));
                      reload();
                    },
                    child: Row(
                      children: [
                        const Icon(Icons.apartment_rounded, color: FX.accent),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(a['hostel_name']?.toString() ?? 'Hostel', style: GoogleFonts.dmSans(fontWeight: FontWeight.w700)),
                              Text('${a['owner_name'] ?? ''} • ${a['city'] ?? ''} • submitted ${fmtDate(a['submitted_at'] ?? a['created_at'])}',
                                  style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
                            ],
                          ),
                        ),
                        StatusChip(a['status']?.toString() ?? ''),
                      ],
                    ),
                  )),
            const SectionTitle('Users by role'),
            FeatureCard(
              child: Wrap(
                spacing: 8,
                runSpacing: 8,
                children: roles.map((r) => Chip(label: Text('${titleCase(r['role'])}: ${r['count']}'))).toList(),
              ),
            ),
          ],
        );
      },
    );
  }
}
